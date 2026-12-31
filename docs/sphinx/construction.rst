Construction
============

1. **Selection.** Stars of the DESI DR1 stellar catalogue with a maximum S/N of the three arms above 50 and a minimum of at least 5. For cool stars, the
   two pipelines (RVS and SP) must agree once their local systematic difference is removed.
2. **Hot stars.** Luminous hot stars enter with their own criteria, because the general ones remove most of them.
3. **Bins.** Bins in log Teff, log g, [Fe/H] and [α/Fe], with minimum widths of 0.03, 0.3, 0.2 and 0.15. The ten stars with the highest blue S/N are used in each bin.
   Stars in bins with fewer than three are kept one by one.
4. **Emission.** Stars with Hα emission are excluded and replaced where possible. In five hot stars the emission is subtracted.
5. **Processing.** Rest frame, air wavelengths, steps of 0.5 Å, correction for extinction where there is an estimate, and normalisation at 5450--5550 Å.
6. **Grouping.** Spectral clustering of the input spectra, with three neighbours and a fixed seed. The observed and model libraries have the same groups.
7. **Distributions.** Each template carries the distributions of the parameters of its stars.

.. list-table:: Version 57 in numbers
   :widths: 70 30

   * - Stars
     - 22,255
   * - Input spectra
     - 5184
   * - Averages of bins (13 of them with only one star)
     - 2484
   * - Stars kept one by one
     - 2700
   * - Hot stars (216 with log g > 6)
     - 1175

The notebook ``build_desi_rsp`` repeats the construction from the public input library.
