# P9 CART rules

One-hot indicators are 0 or 1. Leaves give P(negative).

## 1

```text
if x['medium=talk'] <= 0.5:
    if x['parent_rate'] <= 0.293845668435:
        return 0.36666667  # n=30.00 questions
    else:
        return 0.44541667  # n=40.00 questions
else:
    if x['parent_rate'] <= 0.286087736487:
        if x['parent_rate'] <= 0.236352354288:
            return 0.25555556  # n=30.00 questions
        else:
            return 0.15476190  # n=21.00 questions
    else:
        if x['parent_rate'] <= 0.304946199059:
            return 0.38461538  # n=26.00 questions
        else:
            return 0.29247475  # n=40.00 questions
```

## 2

```text
if x['parent_rate'] <= 0.284366577864:
    if x['occasion=press_tour'] <= 0.5:
        return 0.36363636  # n=22.00 questions
    else:
        if x['parent_rate'] <= 0.176737360656:
            return 0.27083333  # n=20.00 questions
        else:
            return 0.17973856  # n=51.00 questions
else:
    if x['parent_rate'] <= 0.302308812737:
        return 0.45042735  # n=39.00 questions
    else:
        if x['parent_rate'] <= 0.334539011121:
            return 0.22083333  # n=20.00 questions
        else:
            return 0.36192329  # n=74.00 questions
```

## 3

```text
if x['parent_rate'] <= 0.498316496611:
    if x['medium=political_news'] <= 0.5:
        if x['parent_rate'] <= 0.288256466389:
            return 0.23196970  # n=110.00 questions
        else:
            return 0.31845415  # n=102.00 questions
    else:
        if x['parent_rate'] <= 0.306624755263:
            return 0.46989247  # n=31.00 questions
        else:
            return 0.30681818  # n=22.00 questions
else:
    return 0.51031746  # n=21.00 questions
```

## 4

```text
if x['parent_rate'] <= 0.498316496611:
    if x['medium=political_news'] <= 0.5:
        if x['parent_rate'] <= 0.288256466389:
            return 0.21559524  # n=140.00 questions
        else:
            return 0.31845415  # n=102.00 questions
    else:
        if x['parent_rate'] <= 0.306624755263:
            return 0.46989247  # n=31.00 questions
        else:
            return 0.30681818  # n=22.00 questions
else:
    return 0.53257576  # n=22.00 questions
```

## full

```text
if x['parent_rate'] <= 0.284366577864:
    if x['parent_rate'] <= 0.244651950896:
        if x['medium=junket'] <= 0.5:
            return 0.30884058  # n=115.00 questions
        else:
            return 0.12777778  # n=30.00 questions
    else:
        return 0.05797101  # n=23.00 questions
else:
    if x['parent_rate'] <= 0.498316496611:
        if x['parent_rate'] <= 0.449951902032:
            return 0.37826667  # n=125.00 questions
        else:
            return 0.15392015  # n=21.00 questions
    else:
        return 0.53257576  # n=22.00 questions
```
