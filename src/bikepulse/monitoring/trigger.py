"""Що робити із сигналом: чекати, дивитися, перенавчати чи кликати людину."""
from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class Action(StrEnum):
    OK = "OK"                  # усе гаразд
    WATCH = "WATCH"            # запити змінилися або похибка стрибнула один раз
    FIX_DATA = "FIX_DATA"      # зламалися дані: вчитися на них не можна
    RETRAIN = "RETRAIN"        # шкоду підтверджено, запускаємо конвеєр лекції 4
    COOLDOWN = "COOLDOWN"      # шкода є, але ми щойно перенавчали
    CALL_HUMAN = "CALL_HUMAN"  # перенавчання вже не допомогло


@dataclass(frozen=True)
class Window:
    """Підсумок однієї доби. mae дорівнює None, доки справжні тривалості не надійшли."""
    psi_max: float
    auc: float
    refused: float
    mae: float | None = None


@dataclass(frozen=True)
class Rules:
    mae_ref: float = 1.64  # похибка моделі на екзамені
    psi: float = 0.25
    auc: float = 0.70
    refused: float = 0.05
    harm: float = 1.35  # у скільки разів похибка може бути більша за екзаменаційну
    confirm: int = 2  # скільки діб поспіль триває шкода
    cooldown_h: float = 72


def drifted(w: Window, r: Rules) -> bool:
    return w.psi_max > r.psi or w.auc > r.auc


def harmed(w: Window, r: Rules) -> bool:
    return w.mae is not None and w.mae > r.harm * r.mae_ref


def decide(history: list[Window], hours_since_retrain: float, last_retrain_failed: bool = False, rules: Rules = Rules()) -> Action:
    """history: доби за порядком, остання в кінці. Порядок перевірок важливий."""
    now, recent = history[-1], history[-rules.confirm:]
    if now.refused > rules.refused:
        return Action.FIX_DATA
    if len(recent) == rules.confirm and all(harmed(w, rules) for w in recent):
        if last_retrain_failed:
            return Action.CALL_HUMAN
        return Action.RETRAIN if hours_since_retrain >= rules.cooldown_h else Action.COOLDOWN
    return Action.WATCH if drifted(now, rules) or harmed(now, rules) else Action.OK
