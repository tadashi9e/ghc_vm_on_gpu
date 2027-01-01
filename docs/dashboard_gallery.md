# Dashboard Visualization Gallery

This gallery showcases live execution snapshots of various concurrent GHC programs running on **ghc_vm_on_gpu**.

* **Top-Left**: Context state (`Green`: Ready, `Orange`: Suspend, `White`: Spawned, `Dark`: Free)
* **Top-Right**: Variable binding diffusion (`env_bind`)
* **Bottom**: Active vs. suspended process waveform

## Takeuchi Function (`tarai(12, 6, 0, R)`)

Explosive parallel recursion peaking at ~600k concurrent contexts with multiple GPU-resident GC cycles.

```prolog
?- gir_run('examples/tarai.gir', tarai(12, 6, 0, R), 5, Res).
```

![tarai(12, 6, 0, R),StepsPerFrame=5](tarai_12_6_0_step5.gif)

## Sieve of Eratosthenes (`primes(10000, Ps)`)

Deep dynamic stream pipeline where prime filters cascade across hundreds of concurrent processes.


```prolog
?- gir_run('examples/primes.gir', primes(10000, Ps), 100, Res).
```

![primes(10000,Ps),StepsPerFrame=100](primes_10000_step100.gif)

## N-Queens Problem

Parallel search tree expansion finding all solutions (`92` for N=8, `724` for N=10, `2,680` for N=11).

### `queen(8, R)` (92 solutions)

```prolog
?- gir_run('examples/queen.gir', queen(8, R), 5, Res).
```

![queen(8,R),StepPerFrame=5](queen_8_step5.gif)

### `queen(10, R)` (724 solutions)

```prolog
?- gir_run('examples/queen.gir', queen(10, R), 5, Res).
```

![queen(10,R),StepPerFrame=5](queen_10_step5.gif)

### `queen(11, R)` (2,680 solutions)

```prolog
?- gir_run('examples/queen.gir', queen(11, R), 5, Res).
```

![queen(11,R),StepPerFrame=5](queen_11_step5.gif)


