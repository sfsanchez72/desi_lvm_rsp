Use with the LVM-DAP
====================

The LVM-DAP reads the files without changes to its code. The tests used 342 templates for the stellar populations and 36 for the
non-linear parameters (velocity, broadening and extinction). In the configuration file:

.. code-block:: yaml

   rsp-file: /path/to/desi-d57ts-obs-cl-342.fits
   rsp-nl-file: /path/to/desi-d57ts-obs-cl-36.fits

The templates cover 3600--9820.5 Å. Limit the fitted range to them, for example ``w-range: [3700, 9800]``, as in the tests.

What the results mean
---------------------

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Quantity
     - Recommendation
   * - Emission lines
     - The library has little effect if the equivalent width of Hβ is above about 3 Å. In weaker lines, measure them with more than one library, and
       report the difference separately from the statistical error.
   * - Temperature
     - Use it in relative terms. Its errors are correlated with those of the extinction.
   * - [Fe/H]
     - Use it in relative terms, on the scale of the DESI catalogue.
   * - A\ :sub:`V`, [α/Fe]
     - Their range is compressed.
   * - log g, fractions of giants and dwarfs
     - Do not interpret them.
   * - Velocity dispersion
     - Do not interpret it without a study of the resolution.

These recommendations were tested for mean temperatures of 3600--7200 K in mostly unevolved populations.

Values obtained with DESI and with MaStar are on different scales. Do not combine them.

The abundances of the hot templates are not reliable. Where the light in templates above 10,000 K is large, do not use the mean abundances.

Read a library in Python
------------------------

.. code-block:: python

   import numpy as np
   from astropy.io import fits

   with fits.open("desi-d57ts-obs-cl-342.fits") as h:
       flux = h["SPECTRA"].data                         # (templates, wavelengths)
       x = h["SPECTRA"].header
       wave = x["CRVAL1"] + x["CDELT1"] * np.arange(flux.shape[1])     # air, Å
       par = h["PARAMETERS"].data                       # TEFF is log10(Teff/K)
       stars = h["MEMBERS"].data
       print(len(stars[stars["cluster"] == 10]), "stars in template 10")
