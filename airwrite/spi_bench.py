"""Isolated bench test for the SPI/MCU layer, independent of AI authentication."""
import argparse
import time

from .protocol import DryTransport, SpiTransport, load_config, word


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config",default="config/reference.json")
    p.add_argument("--letter",choices=["S","G","R","T"])
    p.add_argument("--duration",type=float,default=1)
    p.add_argument("--spi",action="store_true")
    p.add_argument("--bench-motor",action="store_true",help="Explicit isolated motor bench test")
    a = p.parse_args()
    c = load_config(a.config)
    if not 0 < a.duration <= 5:
        p.error("Bench duration must be 0..5 seconds")
    if a.spi and a.letter and (not a.bench_motor or c.get("mapping_confirmed") is not True):
        p.error("Motor bench requires --bench-motor and a confirmed code mapping")
    bus = SpiTransport(c) if a.spi else DryTransport()
    try:
        bus.send(word(c["control"]["stop"]))
        if a.letter:
            bus.send(word(c["commands"][a.letter]["hex"]))
        end = time.monotonic()+a.duration
        while time.monotonic() < end:
            bus.send(word(c["control"]["heartbeat"]))
            time.sleep(.1)
    finally:
        try:
            bus.send(word(c["control"]["stop"]))
        finally:
            bus.close()


if __name__ == "__main__":
    main()
