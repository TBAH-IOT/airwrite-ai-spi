from __future__ import annotations

from collections import Counter

from .data import CLASSES


def balanced_source_weights(rows,camera_share=.7):
    """Equal mass per class, then requested source mass WITHIN that class.

    If a class has only one available source, it receives the full class mass.
    This avoids accidentally underweighting UNKNOWN when no air negatives exist.
    """
    if not 0<camera_share<1:raise ValueError('camera_share must be in (0,1)')
    counts=Counter((r['label'],r['source']) for r in rows)
    if {r['label'] for r in rows}!=set(CLASSES):raise ValueError('Training requires all five classes')
    for label,source in counts:
        if source not in ('air','kaggle'):raise ValueError(f'Unsupported source {source}')
    weights=[]
    for row in rows:
        label,source=row['label'],row['source']
        both=(label,'air') in counts and (label,'kaggle') in counts
        source_share=(camera_share if source=='air' else 1-camera_share) if both else 1.0
        weights.append(source_share/(len(CLASSES)*counts[(label,source)]))
    return weights


def sampling_report(rows,weights):
    masses=Counter()
    for row,weight in zip(rows,weights):masses[(row['label'],row['source'])]+=weight
    total=sum(weights)
    return {'expected_class_probabilities':{c:sum(v for (label,_),v in masses.items() if label==c)/total for c in CLASSES},
            'expected_source_probabilities':{source:sum(v for (_,s),v in masses.items() if s==source)/total for source in ('air','kaggle')},
            'expected_class_source_probabilities':{f'{label}/{source}':value/total for (label,source),value in sorted(masses.items())}}


def validation_score(report):
    # Air-known accuracy/F1 is the primary task; public UNKNOWN remains monitored.
    air=report['by_source'].get('air')
    public=report['by_source'].get('kaggle')
    if air and public:return .7*air['macro_f1_present_classes']+.3*public['macro_f1_present_classes']
    return report['overall']['macro_f1_present_classes']
