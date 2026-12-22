import sys

from . import effects, stalls

FIGURES = {"1": stalls.protocol, "2": effects.runs, "3": effects.tap, "4": effects.who_gains, "5": stalls.examples}

for number in sys.argv[1:] or FIGURES:
    print(FIGURES[number]())
