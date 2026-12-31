File format
===========

Each file holds one version of the spectra, observed or model. The first ten HDUs are those of the MaStar templates; the last three are new.
*K* is the number of templates, *L* that of wavelengths, *B* that of input spectra and *N* that of stars.

.. list-table::
   :header-rows: 1
   :widths: 8 27 65

   * - HDU
     - Name
     - Content
   * - 0
     - SPECTRA
     - Mean flux, (K, L), normalised at 5450--5550 Å
   * - 1
     - PARAMETERS
     - Parameters of the templates, K rows. TEFF is the logarithm of the temperature
   * - 2
     - ERROR
     - Standard deviation of the input spectra, (K, L). It is not the error of the mean
   * - 3
     - ORG_PARAM
     - Parameters of the input spectra, B rows
   * - 4--9
     - PDF_*
     - Distributions of pairs of parameters, (K, 100, 100)
   * - 10
     - LSF_SIGMA
     - Gaussian σ of the spectral resolution, in Å, (K, L), before resampling
   * - 11
     - NCONTRIB
     - Number of input spectra (not stars) at each wavelength, (K, L)
   * - 12
     - MEMBERS
     - Stars of the templates, N rows

Points to note
--------------

- ``PDF_LOGG_MET`` contains gravity and [α/Fe], not [Fe/H]. The name is kept for compatibility.
- In the ``mod`` files, LSF_SIGMA is a copy of the value of the observed spectra. The resolution of the models has not been verified.
- ``N_ST`` in PARAMETERS is not the number of stars of a template. Count them in MEMBERS.
- ``INPUT`` and ``cluster`` in MEMBERS count from zero.
- The flags of the hot stars (``HOT_FLAG``) are in the table of stars of the input library. Join it with MEMBERS by ``STAR_ID``.

Weights of the stars
--------------------

All the input spectra of a template have the same weight. If a template has :math:`B_k` inputs, and the input *b* is the mean of :math:`m_b` stars, each of these
stars has the weight :math:`1/(B_k m_b)`. Two stars of a sparse bin enter as two inputs, each with the full weight.
