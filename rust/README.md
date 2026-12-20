# Graphest Graphing Engine

<p align="center">
  <img src="images/cover.gif"><br>
  The graph of sin(<i>x</i> ± sin <i>y</i>) (sin <i>x</i> ± <i>y</i>) = cos(sin((sin <i>x</i> ± cos <i>y</i>) (sin <i>y</i> ± cos <i>x</i>))) over [4, 6.5] × [2, 4.5].
</p>

## `graph`

`graph` is the default binary of this crate.

```bash
cargo r --release -- "y = sin(x)"
```

By default:

- The plot will be saved to the file `graph.png` in the current directory.
- The following colors are used:
  - ![Black](images/black.png) The pixel contains a solution.
  - ![Blue](images/blue.png) The pixel may or may not contain a solution.
  - ![White](images/white.png) The pixel does not contain a solution

Run `cargo r --release -- -h` to show usage.

## Conditional Features

- `arb` (enabled by default) - Use [FLINT](https://flintlib.org), in addition to MPFR, as the underlying implementation of interval functions for faster evaluation and additional features.

## Documentation

To build the documentation and open it in the browser, run:

```bash
cargo doc --open --document-private-items
```
