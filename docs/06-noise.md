# Measuring the noise

> Part of the [ts4d documentation](README.md). The code here runs against
> `synthetic_ps.parquet`, which `tools/make_synthetic_ps.py` generates, and
> every number was produced by running it.

## Measure the noise instead of assuming it

Every uncertainty so far has assumed errors are independent. Neighbouring
scatterers share an atmosphere, so they are not, and a spread computed across
nearby sites is optimistic. A semivariogram measures the correlation rather
than assuming it away.

For one epoch, take many pairs of sites and plot half their squared
difference against how far apart they are:

```python
from ts4d.structure import semivariogram

sv = semivariogram(pc, component="LOS", epoch="2019-01-01", model="gaussian")
print(sv)

sv.noise            # per-site one-sigma: the part a site does NOT share
sv.get("nugget")    # its square
sv.sill             # the field variance, where the field has one
sv.get("rng")       # the practical range, in metres
```

The curve flattens at short range onto the **nugget**, the variance each site
has to itself; climbs as the shared part decorrelates; and levels off at the
**sill**, the field variance. `gamma(0+)` is the per-site noise variance and
`gamma(inf)` the field variance, both directly, which is why the half is
there. Hanssen and the turbulence literature use the structure function
`D = 2 * gamma`, available as `sv.structure_function`.

On a synthetic field built with a 6 mm screen over 2 mm of per-site noise, it
returns a nugget of 3.98 against a true 4.00 and a sill of 40.15 against
40.00 — so `sv.noise` is 2.00 against a true 2.00.

### Three things that decide whether you can believe it

**The model shape.** The nugget is an extrapolation of the fitted curve back
to zero separation, so a model too steep at the origin eats into it. On that
same field `exponential` returns 1.68 where `gaussian` returns 2.00. Compare
`chi2_reduced` across models before trusting the number — 61 against 2.7
there.

**Short-range pairs.** Two sites drawn at random from a 100 km scene are
almost never close together, so uniform pair sampling leaves single figures
in the bins where the nugget is read. `sample_pairs` enumerates the short
range exhaustively with a k-d tree and samples at random beyond it, which is
what makes the nugget measurable at all. The bins are log-spaced for the same
reason.

**The sill and the atmosphere.** A turbulent atmosphere is fractal: it has no
sill and no finite variance. Fit a saturating model to it across a wide scene
and the sill and range become whatever the fit needs. Use `model="power_law"`
when the curve has not levelled off by the edge of the data; it has a nugget
but no sill, and `sv.sill` raises rather than inventing one.

