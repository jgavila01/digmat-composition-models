# README — Converted UC (uniaxial compression) equilibrium data

## Main file

```text
hyper/DataConverted/UC_EQ_ALL_AgVe_MULTI.csv
```

## Columns

* `F11` = axial stretch

$$
F_{11}=\lambda_1
$$

* `P11` = nominal stress in MPa

For compression, the convention is:

$$
F_{11}<1,\qquad P_{11}<0
$$

* `A` = material A-value

Known examples: `30`, `50`, `70`, `85`, `95`.

For `DM8530 PPlike`:

```text
A = unknown
```

For `Vero White`:

```text
A = unknown
```

Both values are treated as latent/calibrated material descriptors learned from the mechanical response.

* `P` = Agilus/Tango-like percentage associated with `A`

For `DM8530 PPlike`:

```text
P = 34.00
```

This value is fixed; only the `A` of `DM8530 PPlike` is learned.

For `Vero White`:

```text
P = 0.00
```

because Vero White has 0% Agilus/Tango-like phase.

* `Material` = original material label

Examples:

* `A30 Black`

* `A50 Black`

* `A70 Black`

* `A85 Grey`

* `A95 Grey`

* `DM8530 PPlike`

* `Vero White`

* `q1` = first material family / pigment channel

* `q2` = second material family / pigment channel

## Current material coding

| Material      |       A |       P | q1      | q2        |
| ------------- | ------: | ------: | ------- | --------- |
| A30 Black     |      30 |  100.00 | AgBlack | X         |
| A50 Black     |      50 |   91.70 | AgBlack | VeroWhite |
| A70 Black     |      70 |   81.90 | AgBlack | VeroWhite |
| A85 Grey      |      85 |   74.70 | AgBlack | VeroWhite |
| A95 Grey      |      95 |   63.80 | AgBlack | VeroWhite |
| DM8530 PPlike | unknown |   34.00 | AgBlack | VeroWhite |
| Vero White    | unknown |    0.00 | X       | VeroWhite |

## q1 possible values

* `AgBlack`
* `X`

where:

* `AgBlack` = Agilus/Tango-like black channel
* `X` = absent first channel

## q2 possible values

* `VeroWhite`
* `X`

where:

* `VeroWhite` = VeroWhite-like rigid phase
* `X` = no Vero phase

## A → P mapping for known A-series materials

|  A |      P |
| -: | -----: |
| 30 | 100.00 |
| 50 |  91.70 |
| 70 |  81.90 |
| 85 |  74.70 |
| 95 |  63.80 |

For A50-A95, P = 100 − φ_V, with φ_V the VeroWhite volume fraction (in %) given by Shen and Boyce (arXiv:2609.04399v2, Table 1).

## Materials with a learned A

`DM8530 PPlike` is included with:

```text
A = unknown
P = 34.00
q1 = AgBlack
q2 = VeroWhite
```

This means `P` is fixed at 34, while `A` is not known: it is treated as a latent/calibrated material descriptor learned from the mechanical response.

`Vero White` is included with:

```text
A = unknown
P = 0.00
q1 = X
q2 = VeroWhite
```

This means `A` is not fixed and should be learned/calibrated from the mechanical response, while `P` is fixed to zero because Vero White has no Agilus/Tango-like phase.

## Equilibrium target note

For the A-series materials, the equilibrium curve may be constructed from the load/unload average.

For `Vero White` and `DM8530 PPlike`, the recommended equilibrium target is the load branch only, cut before the post-yield/non-reversible regime.

The current yield-cut criterion is based on tangent stiffness drop:

$$
E_t<0.85\,E_0
$$

where $E_0$ is the initial tangent stiffness and $E_t$ is the local tangent stiffness.
