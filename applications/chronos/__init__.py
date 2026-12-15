"""Chronos: a simultaneous-move strategy game on a 9x9 board (a SLAI application). Both players secretly deploy a formation and plan three to six execution slots per turn and the plans are revealed
and resolved slot by slot. Python backend on the shared ``applications.tools`` server, with a rules engine that is the single source of truth, an NPC, and
a SLAI player that searches, learns and adapts through the real SLAI agents; strict TypeScript client on the shared UI kit."""
__version__ = "3.2.0"
