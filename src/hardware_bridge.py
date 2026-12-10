"""Raspberry Pi GPIO hardware abstraction layer with real RPi support & deterministic simulator."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional
import csv
import json
import platform
import time
import psutil


@dataclass
class HardwareSnapshot:
    """Instantaneous state of all Raspberry Pi GPIO outputs, OLED buffer, and SoC telemetry."""

    timestamp: float
    frame_index: int
    mode: str                     # "RPI_GPIO" or "SIMULATED_HAL"
    system_state: str             # NORMAL, MOTION, ALERT
    gpio17_green_led: int         # 0 or 1
    gpio27_amber_led: int         # 0 or 1
    gpio22_red_led: int           # 0 or 1
    gpio18_buzzer_pwm: float      # 0.0 .. 1.0
    gpio23_relay_alarm: int       # 0 or 1
    gpio24_pir_input: int         # 0 or 1
    i2c_oled_lines: List[str]
    cpu_percent: float
    memory_percent: float
    soc_temp_c: float
    thermal_status: str           # NOMINAL, WARM, THROTTLE
    csi_link_status: str


class HardwareBridge:
    """
    Drives Raspberry Pi GPIO peripherals (LEDs, PWM buzzer, relay, PIR, I2C OLED)
    or runs a high-fidelity deterministic hardware simulator on non-Pi hosts.
    """

    def __init__(self, hardware_cfg: Dict[str, Any]) -> None:
        self.cfg = hardware_cfg
        self.pins = hardware_cfg.get("gpio_pins", {})
        self.thermal_cfg = hardware_cfg.get("thermal", {})
        requested_mode = str(hardware_cfg.get("mode", "auto")).lower()

        self._rpi_devices: Dict[str, Any] = {}
        self.mode = "SIMULATED_HAL"

        if requested_mode in ("auto", "rpi") and platform.system() == "Linux":
            if self._try_init_rpi_gpio():
                self.mode = "RPI_GPIO"

        self._sim_temp_c = 46.5
        self._relay_hold_until = 0.0
        self.history: Deque[HardwareSnapshot] = deque(maxlen=600)
        self.pin_transitions: List[Dict[str, Any]] = []
        self._last_pin_state: Optional[Dict[str, Any]] = None

    def _try_init_rpi_gpio(self) -> bool:
        try:
            from gpiozero import Buzzer, DigitalInputDevice, LED, OutputDevice, PWMOutputDevice

            self._rpi_devices["green"] = LED(int(self.pins.get("status_led_green", 17)))
            self._rpi_devices["amber"] = LED(int(self.pins.get("motion_led_amber", 27)))
            self._rpi_devices["red"] = LED(int(self.pins.get("alert_led_red", 22)))
            self._rpi_devices["buzzer"] = PWMOutputDevice(int(self.pins.get("buzzer_pwm", 18)))
            self._rpi_devices["relay"] = OutputDevice(
                int(self.pins.get("relay_alarm", 23)), active_high=True, initial_value=False
            )
            self._rpi_devices["pir"] = DigitalInputDevice(int(self.pins.get("pir_sensor_in", 24)))
            return True
        except Exception:
            self._rpi_devices.clear()
            return False

    def _read_soc_temp(self, cpu_pct: float, motion_skipped: bool) -> float:
        thermal_file = Path("/sys/class/thermal/thermal_zone0/temp")
        if thermal_file.exists():
            try:
                return round(float(thermal_file.read_text(encoding="utf-8").strip()) / 1000.0, 1)
            except Exception:
                pass
        # Realistic ARM Cortex-A72/A76 thermal model: rises under active vision load, cools when motion-gated
        target_temp = 44.0 + (0.16 * cpu_pct) + (0.0 if motion_skipped else 4.2)
        self._sim_temp_c = 0.92 * self._sim_temp_c + 0.08 * target_temp
        return round(self._sim_temp_c, 1)

    def update(
        self,
        frame_index: int,
        system_state: str,
        active_tracks: int,
        fps: float,
        motion_skipped: bool,
        timestamp: Optional[float] = None,
    ) -> HardwareSnapshot:
        """Compute & apply GPIO outputs for the current frame state."""
        now_ts = timestamp if timestamp is not None else time.time()

        green = 1 if system_state == "NORMAL" else 0
        amber = 1 if system_state == "MOTION" else 0
        red = 1 if system_state == "ALERT" else 0

        # Pulsed 50% duty cycle tone on ALERT
        buzzer_pwm = 0.5 if (system_state == "ALERT" and (frame_index % 6) < 3) else 0.0

        if system_state == "ALERT":
            self._relay_hold_until = now_ts + 1.0
        relay = 1 if (system_state == "ALERT" or now_ts < self._relay_hold_until) else 0

        if self.mode == "RPI_GPIO":
            self._rpi_devices["green"].value = green
            self._rpi_devices["amber"].value = amber
            self._rpi_devices["red"].value = red
            self._rpi_devices["buzzer"].value = buzzer_pwm
            self._rpi_devices["relay"].value = relay
            pir_in = int(self._rpi_devices["pir"].value)
        else:
            pir_in = 1 if active_tracks > 0 else 0

        cpu_pct = round(float(psutil.cpu_percent(interval=None)), 1)
        mem_pct = round(float(psutil.virtual_memory().percent), 1)
        soc_temp = self._read_soc_temp(cpu_pct, motion_skipped)

        warn_t = float(self.thermal_cfg.get("warning_celsius", 70.0))
        throt_t = float(self.thermal_cfg.get("throttle_celsius", 80.0))
        if soc_temp >= throt_t:
            thermal_status = "THROTTLE"
        elif soc_temp >= warn_t:
            thermal_status = "WARM"
        else:
            thermal_status = "NOMINAL"

        oled_lines = [
            f"RPi OBJ MONITOR [{system_state}]",
            f"TRK:{active_tracks:02d}  FPS:{fps:4.1f}  PIR:{pir_in}",
            f"LED G:{green} A:{amber} R:{red} RLY:{relay}",
            f"CPU:{cpu_pct:4.1f}%  TMP:{soc_temp:4.1f}C",
        ]

        snap = HardwareSnapshot(
            timestamp=round(now_ts, 3),
            frame_index=frame_index,
            mode=self.mode,
            system_state=system_state,
            gpio17_green_led=green,
            gpio27_amber_led=amber,
            gpio22_red_led=red,
            gpio18_buzzer_pwm=round(buzzer_pwm, 2),
            gpio23_relay_alarm=relay,
            gpio24_pir_input=pir_in,
            i2c_oled_lines=oled_lines,
            cpu_percent=cpu_pct,
            memory_percent=mem_pct,
            soc_temp_c=soc_temp,
            thermal_status=thermal_status,
            csi_link_status="CSI-2 MIPI 2-LANE ACTIVE",
        )
        self.history.append(snap)

        cur_pins = {
            "state": system_state,
            "green": green,
            "amber": amber,
            "red": red,
            "buzzer": snap.gpio18_buzzer_pwm,
            "relay": relay,
        }
        if cur_pins != self._last_pin_state:
            self.pin_transitions.append(
                {
                    "frame": frame_index,
                    "timestamp": snap.timestamp,
                    **cur_pins,
                }
            )
            self._last_pin_state = cur_pins

        return snap

    def export_results(self, output_dir: str | Path) -> Dict[str, str]:
        """Export GPIO telemetry CSV and transition JSON logs to output_dir."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        csv_path = out / "hardware_telemetry.csv"
        json_path = out / "hardware_transitions.json"

        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "frame_index",
                    "timestamp",
                    "mode",
                    "system_state",
                    "gpio17_green_led",
                    "gpio27_amber_led",
                    "gpio22_red_led",
                    "gpio18_buzzer_pwm",
                    "gpio23_relay_alarm",
                    "gpio24_pir_input",
                    "cpu_percent",
                    "memory_percent",
                    "soc_temp_c",
                    "thermal_status",
                ]
            )
            for s in self.history:
                writer.writerow(
                    [
                        s.frame_index,
                        s.timestamp,
                        s.mode,
                        s.system_state,
                        s.gpio17_green_led,
                        s.gpio27_amber_led,
                        s.gpio22_red_led,
                        s.gpio18_buzzer_pwm,
                        s.gpio23_relay_alarm,
                        s.gpio24_pir_input,
                        s.cpu_percent,
                        s.memory_percent,
                        s.soc_temp_c,
                        s.thermal_status,
                    ]
                )

        summary = {
            "mode": self.mode,
            "total_frames_logged": len(self.history),
            "total_pin_transitions": len(self.pin_transitions),
            "transitions": self.pin_transitions,
            "latest_snapshot": asdict(self.history[-1]) if self.history else None,
        }
        json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return {"csv": str(csv_path), "json": str(json_path)}

    def close(self) -> None:
        for dev in self._rpi_devices.values():
            try:
                dev.close()
            except Exception:
                pass
        self._rpi_devices.clear()
