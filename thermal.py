"""Run repeated prefill, logging thermal and battery sensor readings at 1 Hz."""

import csv
import subprocess
import sys
import time
from pathlib import Path


def read(path):
    try:
        return path.read_text().strip()
    except OSError:
        return ""


def maximum(devices):
    values = [int(x) for zone in devices if (x := read(zone / "temp")).isdigit()]
    return max(values) / 1000 if values else ""


zones = list(Path("/sys/class/thermal").glob("thermal_zone*"))
gpu = [z for z in zones if read(z / "type").startswith("gpuss")]
cpu = [z for z in zones if read(z / "type").startswith("cpu-")]
battery = Path("/sys/class/power_supply/qcom-battmgr-bat")
prefix = ".lab/sustained-" + sys.argv[1]
gpu_freq = Path("/sys/class/devfreq/3d00000.gpu/cur_freq")
usb = battery.parent / "qcom-battmgr-usb" / "online"
with open(prefix + ".csv", "w") as out:
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(
        ["seconds", "gpu_max_C", "cpu_max_C", "battery_status", "battery_power_uW", "gpu_hz", "usb_online"]
    )
    start = time.monotonic()
    with subprocess.Popen(
        [
            "./measure.sh",
            sys.argv[1],
            sys.argv[2],
            prefix,
            "-p",
            "2048",
            "-n",
            "0",
            "-fa",
            "1",
            "-r",
            "16",
        ]
    ) as run:
        while run.poll() is None:
            writer.writerow(
                [
                    round(time.monotonic() - start, 2),
                    maximum(gpu),
                    maximum(cpu),
                    read(battery / "status"),
                    read(battery / "power_now"),
                    read(gpu_freq),
                    read(usb),
                ]
            )
            out.flush()
            time.sleep(1)
        sys.exit(run.returncode)
