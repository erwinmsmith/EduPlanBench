"""Verified course lecture handles and concrete review prompts. No outcome labels."""

import json
import re
from copy import copy
from dataclasses import dataclass
from datetime import datetime, time
from pathlib import Path

from ..bridge.source import LOCAL, save
from ..offering.source import registrations
from ..portfolio.source import load
from ..transfer.integrated import integrate
from .core import TOPIC, rubric


def guide():
    return json.loads(Path(__file__).with_name("lectures.json").read_text())


def resolve(resources, ids, code):
    prefix = re.compile(re.escape(code) + r"(?!\d)", re.IGNORECASE)
    choices = {
        ids.get(r["resource_id"])
        for r in resources
        if r["resource_id"].startswith("V_")
        and r["titles"]
        and prefix.match("".join(r["titles"][-1].split()))
    }
    if None in choices or len(choices) != 1:
        raise ValueError("Lecture code must resolve to one video in this course")
    return choices.pop()


def bind(root, catalog, folder, ids, samples, rosters):
    _, lookup = integrate(catalog)
    labels = rubric(lookup)
    course = {
        g: catalog["graphs"][key]["course"]
        for key, (g, _) in lookup.items()
        if g in labels
    }
    with (root / "entities/course.json").open() as f:
        resources = {
            c["id"]: c["resource"]
            for c in map(json.loads, f)
            if c["id"] in course.values()
        }
    spec = guide()
    videos = {
        g: {
            code: resolve(resources[course[g]], ids, code)
            for code in sorted(set(m.values()))
        }
        for g, m in spec["mapping"].items()
    }
    save(folder, "lectures", videos)
    for k, seqs in samples.items():
        cohorts = load(folder, k)
        records = {}
        for arm in ("streams", "direct_streams"):
            rows = []
            for t in cohorts[arm]:
                g = t["graph"]
                row = t["row"]
                spans = []
                if g in labels:
                    chosen = set(videos[g].values())
                    day = registrations(rosters[k][row])[course[g]].date()
                    base = datetime.combine(day, time.min, tzinfo=LOCAL).timestamp()
                    for vid, segs in seqs[row]:
                        if ids[vid] not in chosen:
                            continue
                        for seg in segs:
                            start = seg["local_start_time"] - base
                            length = seg["end_point"] - seg["start_point"]
                            if length > 0 and seg["speed"] > 0:
                                spans.append(
                                    [ids[vid], start, start + length / seg["speed"]]
                                )
                rows.append(spans)
            records[arm] = rows
        save(folder, k + "_lessons", records)


def teaching_library(library, labels, videos):
    """Use the specified course lesson even if its transcript omits the topic word."""
    result = {}
    spec = guide()
    for g, tags in labels.items():
        b = copy(library[g])
        media = [dict(x) for x in b.media]
        for i, tag in tags.items():
            code = spec["mapping"][g][tag["item"]]
            media[i][TOPIC] = (videos[g][code],)
        b.media = tuple(media)
        result[g] = b
    return result


@dataclass(frozen=True)
class Activity:
    case: int
    focus: str
    role: str
    prompt: str
    lecture: str | None
    video: str | None


def explain(links, g, tags, spec):
    """Turn a valid conference into a concrete comparison using only its chosen cases."""

    def activity(step):
        label = tags[step.case]
        code = spec["mapping"][g][label["item"]]
        prompt = spec["prompts"][code]
        return Activity(
            step.case,
            label["cue"],
            step.activity,
            prompt,
            code if step.activity == "repair" else None,
            step.video,
        )

    return tuple(tuple(activity(step) for step in x.steps) for x in links)
