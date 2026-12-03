# Decidora Rust port: noul runtime

Минимальный Rust-инференс для `noul` на int8 bundle. Поддерживает
`separate_positions`, `state_max`, 12 слоёв и `noul`-голову. Choice/score/span
не реализованы: это benchmark-порт, а не полный runtime.

## Сборка

Linux/macOS:

```sh
cargo build --release
```

Windows: MSVC `link.exe` может отсутствовать. Рабочий вариант - GNU toolchain
и MinGW-w64 (WinLibs):

```powershell
rustup toolchain install stable-x86_64-pc-windows-gnu --profile minimal
$mingw = "$env:MINGW_HOME\bin"
$env:PATH = "$mingw;$env:PATH"
$env:CARGO_TARGET_X86_64_PC_WINDOWS_GNU_LINKER = "$mingw\x86_64-w64-mingw32-gcc.exe"
cargo +stable-x86_64-pc-windows-gnu build --release
```

Бинарник: `target/release/decidora-e2e.exe`.

## Запуск

```sh
decidora-e2e <bundle> <cases.jsonl> [iters]
```

Печатает по строке на кейс: `{"p": float, "ms": [...]}`.

## E2E

```sh
python scripts/e2e_bench.py --iters 5
```

Сравнивает Python/PyTorch, Python/NumPy, PHP, JS и Rust на одном int8 bundle
и одних кейсах. Проверяет `max_gap < 1e-4` и совпадение решения.

Замер на RTX 4060 host CPU, 10 кейсов, int8 stage16b:

| движок | p50 | p95 | max gap |
|---|---:|---:|---:|
| Python PyTorch | 6.00 ms | 7.15 ms | 0 |
| Python NumPy | 8.58 ms | 10.61 ms | 9.5e-8 |
| Rust | 28.35 ms | 33.80 ms | 1.2e-7 |
| PHP | 201.1 ms | 220.1 ms | 8.7e-8 |
| JS | 214.4 ms | 259.7 ms | 8.3e-8 |

Rust использует `matrixmultiply`; без BLAS он всё равно в 7 раз быстрее PHP/JS,
но медленнее PyTorch/BLAS на коротком входе.
