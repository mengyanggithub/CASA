# CASA-v1_E005：system extensions / appendix

## 状态

```text
deferred
```

## Hypothesis

CASA-k、multi-version top-k constraints 和 active-set small QP 可能提升系统可扩展性，但它们属于 CASA-system / appendix extension。

## Deferred Components

- CASA-k；
- multi-version top-k constraints；
- active-set small QP；
- amortized / approximate drift direction control。

## 进入条件

```text
CASA-default layer has stable positive evidence and implementation cost is justified.
```

## 理论边界

CASA-k 复用 drift direction，因此是 amortized / approximate control，不继承 exact per-step fixed-batch projection guarantee。multi-version constraints 是 asynchronous system extension，不是 CASA principle 本身。

## 禁止事项

不要在第一轮 MVP 中实现。不要把 system extension 写成主方法核心。
