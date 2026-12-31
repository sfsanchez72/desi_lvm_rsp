Tests
=====

LVM spectra
-----------

270 spectra of 15 exposures, in three fields (Rosette nebula, LMC and IC 1613), fitted with DESI and with the corrected MaStar templates.

- The quality of the fits is the same: the median over the exposures of the ratio of χ² is 0.999 ± 0.002.
- The parameters change: +430 K in temperature, +0.62 in log g, −0.14 in [Fe/H] and +0.20 in [α/Fe] (medians).
- The change in Hβ depends on its equivalent width (EW):

.. list-table::
   :header-rows: 1

   * - EW (Å)
     - Spectra
     - Median absolute change of Hβ
     - Of Hα/Hβ
   * - < 1
     - 25
     - 21.5 %
     - 17.1 %
   * - 1--3
     - 86
     - 8.6 %
     - 6.7 %
   * - 3--10
     - 51
     - 3.2 %
     - 3.1 %
   * - 10--30
     - 48
     - 0.8 %
     - 0.8 %
   * - > 30
     - 47
     - 0.4 %
     - 0.3 %

These values are the sensitivity to the library, not an error.

- In the ten spectra with DESI temperatures above 14,000 K, the He I absorption is closer to the DESI models than to those of MaStar.

Simulated spectra
-----------------

660 spectra of single DESI stars and mixtures that are not in the templates, fitted with version 57; 625 have an independent fit. The slope is that of the recovered against the injected values.

.. list-table::
   :header-rows: 1

   * - Parameter
     - Offset, stars
     - Slope, stars
     - Slope, mixtures
   * - log Teff
     - −0.009
     - 1.11
     - 1.10
   * - log g
     - −0.11
     - 0.52
     - 0.56
   * - [Fe/H]
     - −0.21
     - 0.85
     - 0.87
   * - [α/Fe]
     - +0.05
     - 0.64
     - 0.76
   * - A\ :sub:`V` (mag)
     - −0.12
     - 0.81
     - 0.80

The simulations have no cool giants and no stars hotter than 10,000 K.

Each library fitted with the other
----------------------------------

Of the 371 MaStar averages with log g < 3.5 and at least 3500 K, 162 are fitted as dwarfs with DESI, and 88 with MaStar itself. In the opposite direction, MaStar fits as dwarfs 20 of the 73
DESI templates with log g < 3.5, and changes [Fe/H] by +0.21 and [α/Fe] by −0.18 dex. Each library brings the solution towards its own scale.

The notebook ``validate_desi_rsp`` shows these results from tables.
