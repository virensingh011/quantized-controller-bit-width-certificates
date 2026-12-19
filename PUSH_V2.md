# Publishing v2 (git commands)

From a clone of your repository (replace the files with this folder's contents first):

    git clone https://github.com/virensingh011/quantized-controller-bit-width-certificates.git
    cd quantized-controller-bit-width-certificates
    # copy everything from this release folder over the clone (keep the .git folder), then:
    cp -r ../release/quantized-controller-bit-width-certificates/. .
    # copy your real serial logs into embedded/pico/results/ (see the README there)
    git status
    git add -A
    git commit -m "v2: RP2040 hardware validation, float32 baseline, exhaustive on-chip check, flash-size tool"
    git push origin main
    git tag -a v2.0 -m "v2.0: hardware validation on RP2040"
    git push origin v2.0

Then on GitHub: Releases > Draft a new release > choose tag v2.0 > paste RELEASE_NOTES_v2.md > Publish.
If the Zenodo-GitHub integration is on, publishing the release creates a new Zenodo version automatically.

Before tagging, rebuild once on the Pico (embedded/pico: cmake -G Ninja -DCMAKE_BUILD_TYPE=Release .. ; ninja),
flash bench_ram_gcc.uf2 and check the pendulum 4-bit result: 99,695 cycles and out= 53, -32, -52, 0, -247, -757.
