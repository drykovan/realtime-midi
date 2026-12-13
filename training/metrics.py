"""One-to-one event scoring at observed emission timestamps."""
from collections import defaultdict

import numpy as np

from .data import RATE


def match(reference, predicted, tolerance):
    # Dynamic programming maximizes count, then minimizes absolute timing
    # error. Events are ordered and each event is used at most once.
    n, m = len(reference), len(predicted)
    score = np.zeros((n+1, m+1), dtype=np.int64)
    cost = max(n, m)*tolerance+1
    action = np.zeros((n+1, m+1), dtype=np.uint8)
    for i, ref in enumerate(reference, 1):
        for j, pred in enumerate(predicted, 1):
            left, up = score[i, j-1], score[i-1, j]
            score[i, j], action[i, j] = (left, 1) if left >= up else (up, 2)
            error = abs(pred-ref)
            value = score[i-1, j-1]+cost-error
            if error <= tolerance and value > score[i, j]:
                score[i, j], action[i, j] = value, 3
    result = []
    while n and m:
        step = action[n, m]
        if step == 3:
            result.append((n-1, m-1))
        if step in (2, 3):
            n -= 1
        if step in (1, 3):
            m -= 1
    return result[::-1]


def summarize(examples):
    ref_count = pred_count = pitch_ok = octave = transitions = transition_ok = 0
    repeated, repeated_ok, samples = 0, 0, 0
    deltas, raw_deltas, offsets, durations = [], [], [], []
    raw_pred_count = 0
    for truth, result in examples:
        ref = truth["notes"]
        pred = result["notes"]
        ref_count += len(ref)
        pred_count += len(pred)
        samples += truth["samples"]
        raw = result["onsets"]
        raw_pred_count += len(raw)
        ref_on = [n["on"] for n in ref]
        for i, j in match(ref_on, raw, round(RATE*.05)):
            raw_deltas.append(raw[j]-ref_on[i])
        pairs = match(ref_on, [n["on"] for n in pred], round(RATE*.05))
        links = dict(pairs)
        for i, j in pairs:
            x, y = ref[i], pred[j]
            diff = y["pitch"]-x["pitch"]
            pitch_ok += diff == 0
            octave += diff != 0 and diff % 12 == 0
            deltas.append(y["on"]-x["on"])
            offsets.append(abs(y["off"]-x["off"]))
            durations.append(abs((y["off"]-y["on"])-(x["off"]-x["on"])))
        for i in range(1, len(ref)):
            step = ref[i]["pitch"]-ref[i-1]["pitch"]
            correct = (i in links and i-1 in links
                       and pred[links[i]]["pitch"] == ref[i]["pitch"]
                       and pred[links[i-1]]["pitch"] == ref[i-1]["pitch"])
            if step:
                transitions += 1
                transition_ok += correct
            else:
                repeated += 1
                repeated_ok += correct

    def ratio(a, b):
        return round(a/b, 6) if b else None

    def timing(values, emitted):
        count = len(values)
        late = [v for v in values if v >= 0]
        return dict(precision_50ms=ratio(count, emitted), recall_50ms=ratio(count, ref_count),
                    f1_50ms=ratio(2*count, emitted+ref_count),
                    unmatched_predictions=emitted-count, missed=ref_count-count,
                    false_triggers_per_minute=ratio((emitted-count)*RATE*60, samples),
                    early_matches=count-len(late),
                    causal_recall={str(ms): ratio(sum(0 <= v <= RATE*ms/1000 for v in values), ref_count)
                                   for ms in (5, 10, 15)},
                    latency_ms={str(p): round(float(np.percentile(late, p)*1000/RATE), 3) if late else None
                                for p in (50, 90, 99)})

    return {"references": ref_count, "seconds": round(samples/RATE, 3),
            "note_on": timing(deltas, pred_count), "attack_head": timing(raw_deltas, raw_pred_count),
            "pitch_accuracy_matched": ratio(pitch_ok, len(deltas)),
            "octave_error_rate_matched": ratio(octave, len(deltas)),
            "pitch_transition_recall": ratio(transition_ok, transitions),
            "repeated_note_recall": ratio(repeated_ok, repeated),
            "mean_absolute_offset_ms": round(float(np.mean(offsets)*1000/RATE), 3) if offsets else None,
            "mean_absolute_duration_ms": round(float(np.mean(durations)*1000/RATE), 3) if durations else None}


def report(rows):
    groups = defaultdict(list)
    for record, truth, predicted in rows:
        item = (truth, predicted)
        for key in ("overall", "instrument/"+record["family"], "domain/"+record["domain"],
                    "labels/"+record["label_source"]):
            groups[key].append(item)
    return {key: summarize(items) for key, items in sorted(groups.items())}
