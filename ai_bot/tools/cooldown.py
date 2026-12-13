"""Раздельные кулдауны: защита может быть быстрее пушей и заклинаний."""

from __future__ import annotations


def cooldown_for(role: str, attack: float, defense: float) -> float:
    return defense if role.startswith("def_") else attack
