<?php
declare(strict_types=1);

/**
 * Optional C accelerator for the Decidora PHP port.
 *
 * DecidoraKernel runs the ELECTRA encoder on flat float buffers and calls CBLAS
 * sgemm from a runtime-loaded OpenBLAS. PHP keeps the tokenizer and the typed
 * heads; it only sends token ids, positions and block ids and reads back the
 * hidden states.
 *
 * Build (any C compiler works, zig bundles one):
 *   zig cc -O3 -shared -o kernel.dll kernel.c                            (Windows)
 *   zig cc -O3 -shared -fPIC -ldl -o libdecidora_kernel.so kernel.c      (Linux)
 *   zig cc -O3 -dynamiclib -fPIC -o libdecidora_kernel.dylib kernel.c    (macOS)
 *
 * Loading order: DECIDORA_KERNEL=<path|none>, then kernel.dll /
 * libdecidora_kernel.so next to this file. Without a compiled kernel
 * Decidora.php keeps working through its own forward pass.
 */
final class DecidoraKernel
{
    private const DTYPES = ['f32' => 0, 'q4' => 1, 'int8' => 2];
    /** Typed heads and the question projection stay in PHP. */
    private const HEADS = ['choice.', 'score.', 'span.', 'noul.', 'head_norm.'];

    private FFI $ffi;
    /** @var FFI\CData */
    private $model;
    private int $hidden;
    private bool $alive = false;

    /**
     * @param array<string, mixed> $meta decoded meta.json
     */
    public function __construct(array $meta, string $bin, ?string $blasPath = null, ?string $libPath = null)
    {
        $lib = $libPath ?? self::find();
        if ($lib === null) {
            throw new RuntimeException('No Decidora kernel library found.');
        }
        $this->ffi = FFI::cdef(<<<'C'
            void* td_create(const uint8_t* bin, size_t len);
            void td_destroy(void* m);
            int td_add_tensor(void* m, const char* name, int dtype, int rows, int cols,
                              size_t offset, size_t scale_offset);
            int td_cfg(void* m, int d, int layers, int heads, int emb, float ln_eps,
                       int separate);
            int td_blas(void* m, const char* path);
            int td_prepare(void* m);
            int td_forward(void* m, const int32_t* ids, const int32_t* pos, const int32_t* blk,
                           int T, float* out);
            const char* td_error(void* m);
            int td_has_blas(void* m);
        C, $lib);

        $n = strlen($bin);
        $buf = $this->ffi->new('uint8_t[' . max(1, $n) . ']');
        FFI::memcpy($buf, $bin, $n);
        $this->model = $this->ffi->td_create($buf, $n);

        try {
            foreach ($meta['tensors'] as $t) {
                $name = (string) $t['name'];
                $shape = $t['shape'];
                if ($shape === [] || self::isHead($name)) {
                    continue;
                }
                if (count($shape) === 1) {
                    $rows = 1;
                    $cols = (int) $shape[0];
                } else {
                    $rows = (int) $shape[0];
                    $cols = (int) $shape[1];
                }
                $dtype = self::DTYPES[$t['dtype']] ?? null;
                if ($dtype === null) {
                    continue;
                }
                $rc = $this->ffi->td_add_tensor(
                    $this->model,
                    $name,
                    $dtype,
                    $rows,
                    $cols,
                    (int) $t['offset'],
                    (int) ($t['scale_offset'] ?? 0),
                );
                if ($rc !== 0) {
                    throw new RuntimeException('td_add_tensor failed for ' . $name);
                }
            }
            $cfg = $meta['config'];
            $this->hidden = (int) $cfg['hidden_size'];
            $this->ffi->td_cfg(
                $this->model,
                $this->hidden,
                (int) $cfg['num_layers'],
                (int) $cfg['num_heads'],
                (int) $cfg['emb_dim'],
                (float) $cfg['layer_norm_eps'],
                !empty($cfg['separate_positions']) ? 1 : 0,
            );
            if ($blasPath !== null) {
                $this->ffi->td_blas($this->model, $blasPath);
            }
            if ($this->ffi->td_prepare($this->model) !== 0) {
                throw new RuntimeException('kernel prepare: ' . $this->error());
            }
            $this->alive = true;
        } catch (Throwable $e) {
            $this->ffi->td_destroy($this->model);
            $this->alive = false;
            throw $e;
        }
    }

    public function __destruct()
    {
        if ($this->alive) {
            $this->ffi->td_destroy($this->model);
            $this->alive = false;
        }
    }

    private static function isHead(string $name): bool
    {
        foreach (self::HEADS as $prefix) {
            if (str_starts_with($name, $prefix)) {
                return true;
            }
        }
        return false;
    }

    public static function find(): ?string
    {
        if (!extension_loaded('ffi')) {
            return null;
        }
        $env = getenv('DECIDORA_KERNEL');
        if ($env === 'none') {
            return null;
        }
        if (is_string($env) && $env !== '') {
            return is_file($env) ? $env : null;
        }
        $names = PHP_OS_FAMILY === 'Windows'
            ? ['kernel.dll']
            : (PHP_OS_FAMILY === 'Darwin'
                ? ['libdecidora_kernel.dylib', 'kernel.dylib']
                : ['libdecidora_kernel.so', 'kernel.so']);
        foreach ($names as $name) {
            $path = __DIR__ . DIRECTORY_SEPARATOR . $name;
            if (is_file($path)) {
                return $path;
            }
        }
        return null;
    }

    public function error(): string
    {
        return FFI::string($this->ffi->td_error($this->model));
    }

    public function hasBlas(): bool
    {
        return $this->ffi->td_has_blas($this->model) === 1;
    }

    /**
     * @param list<int> $ids
     * @param list<int> $positions
     * @param list<int> $blocks
     * @return list<float> T x hidden, flat
     */
    public function forward(array $ids, array $positions, array $blocks): array
    {
        $t = count($ids);
        $iIds = $this->ints($ids, $t);
        $iPos = $this->ints($positions, $t);
        $iBlk = $this->ints($blocks, $t);
        $n = $t * $this->hidden;
        $out = $this->ffi->new("float[$n]");
        if ($this->ffi->td_forward($this->model, $iIds, $iPos, $iBlk, $t, $out) !== 0) {
            throw new RuntimeException('kernel forward: ' . $this->error());
        }
        return array_values(unpack('g*', FFI::string($out, $n * 4)));
    }

    /** @param list<int> $a */
    private function ints(array $a, int $t): FFI\CData
    {
        $c = $this->ffi->new("int32_t[$t]");
        for ($i = 0; $i < $t; $i++) {
            $c[$i] = $a[$i];
        }
        return $c;
    }
}
