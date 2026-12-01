# Audio authenticity and spoken claim review

Bodh studies recording provenance and retrieves evidence for spoken factual claims. These tasks use separate inputs and evaluation criteria.

## What can confound an authenticity detector

Behavioral Signals' public demo contains one bona fide and one spoofed clip in each of 11 languages. All files were 16 kHz mono PCM. Median duration was **6.19 s for genuine clips and 3.14 s for spoofs**. The median within-language quiet-frame gap fell from **21.3 to 3.7 percentage points** after excluding quiet edges. The sample contains different utterances and two spoof generators. Recording and editing differences can explain part of the observed gap. [Behavioral Signals dataset card](https://huggingface.co/datasets/behavioralsignals/deepfake-detection-demo)

The [evaluation report](evaluation.md) describes reused VCTK speakers and recordings that the official speaker ID check alone missed, along with the resulting model comparisons. Müller et al. documented substantial cross-domain degradation when detectors were evaluated on web-collected speech. [Müller et al.](https://arxiv.org/abs/2203.16263)

## Dataset shortlist

| Dataset | Labels and access | Research use and limits |
| --- | --- | --- |
| Behavioral Signals Deepfake Detection Demo | 22 WAV files, two synthesis providers, 11 languages. Downloaded from a pinned dataset revision. The publisher's card identifies Common Voice 17.0 as the source for bona fide clips and cloning references. The card carries no explicit dataset-wide license. [Publisher card](https://huggingface.co/datasets/behavioralsignals/deepfake-detection-demo) | Small engineering and confound check. There is no public speaker grouping in the metadata. Keep audio and per-clip output local. |
| ASVspoof 2019 Logical Access | Downloaded 600 official clips from Edinburgh's public archive endpoint. The release includes train/dev/eval protocols with speaker IDs, class labels and attack IDs. Edinburgh lists ODC-By for database rights. [Release](https://doi.org/10.7488/ds/2555) · [Corpus paper](https://arxiv.org/abs/1911.01601) | First controlled local benchmark. Bodh audits underlying recording and speaker IDs in addition to the protocol fields. Evaluation includes known and unseen algorithms, accounting for aliases A04/A16 and A06/A19. VCTK-derived, controlled English speech from an older synthesis cohort. |
| ASVspoof 5 | Official Zenodo release with crowdsourced recordings from around 2,000 speakers and access to Track 1 protocols. Consult its README and license. [Release](https://zenodo.org/records/14498691) · [Corpus paper](https://doi.org/10.1016/j.csl.2025.101825) | Broader future stress test for codec and synthesis conditions. Start with a documented subset that fits the disk budget. Challenge conditions do not cover every real distribution. |
| In-the-Wild | Authors describe 37.9 hours (17.2 hours spoofed) of English public-figure speech drawn from the web. Bodh evaluated a balanced 200-clip sample across 54 speakers. [Paper](https://arxiv.org/abs/2203.16263) · [Project download](https://deepfake-demo.aisec.fraunhofer.de/in_the_wild) | External pilot and controlled background-noise test. Keep segments from the same parent recording together where origin IDs exist. Audit identity, domain, encoding, label evidence and rights before using the material. |
| AVeriTeC | Bodh indexes 500 development claims with annotated evidence and verdicts. [Dataset](https://fever.ai/dataset/averitec.html) | Exact-match fact-check lookup and candidate evidence retrieval. The local benchmark measures retrieval in the supplied evidence pool. |

## Computational budget

The reference system was an Apple M3 Pro MacBook Pro with an 11-core CPU and 18 GB of unified memory. The local research runs used ARM64 Python 3.12.2, NumPy 1.26.4, SciPy 1.13.1, Matplotlib 3.8.4 and FFmpeg 9.0.2.

The 22-clip speech pilot took **1.80 seconds** including report and plot generation, with about **177 MiB peak Python RSS**. That memory figure excludes the FFmpeg child processes. The run used serial clip processing and one OpenBLAS thread.

Caching 40-band float32 frames at 100 frames/s takes about 55 MiB per audio hour. Float32 mono 16 kHz waveforms take about 220 MiB per hour. The 600-clip ASVspoof sample occupies about 39 MiB. The spectrogram Transformer has 575,488 encoder parameters, and the 20-epoch CPU pretraining run took about 19 seconds on the reference system.

## Evaluation design

- **Provenance.** Freeze source hashes, versions, licenses, grouping keys and official splits before development. Count missing groups and metadata. Match source recordings and detect overlap beyond exact file hashes, including re-encodes and clips with shared parents. Keep generator families and channels separate when the evaluation question calls for it.
- **Detection.** Later, lock thresholds on development data, report EER, ROC-AUC and error rates at application-relevant operating points. If reporting precision or calibration, state the assumed class prevalence and sample selection. Report per-generator and per-condition counts, clustered uncertainty by source or speaker, and a genuine cross-corpus holdout. Use an ASV-specific cost metric only for the corresponding challenge protocol.
- **Shared representations.** The 16 kHz log-mel view is a compact baseline. Preserve native originals so later studies can quantify effects of bandwidth, codecs, recording gain or preprocessing. Use a separate feature set for prosody once pitch and timing measures are validated on representative speech. Keep asset metadata for future frame-level and cross-modal analyses.

All experiments ran locally. The Transformer used random initialization and weights learned in the documented Bodh runs. The source publishers provided the speech datasets. See the [reproduction guide](reproduction.md) for acquisition and analysis commands.
