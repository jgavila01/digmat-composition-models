# Channel-die tests of the printed crown disks

Disks of 40 mm diameter and 10.5 mm thickness, printed as an A30 Black matrix with an A60, A70 or A95 crown, were
compressed across the diameter inside a lubricated channel whose walls hold the faces (plane strain): to 4.8 mm of
platen displacement (diametral strain 0.12) at 0.4 mm/s (0.01 /s) and back, two tests per crown (B. Shen, Dec 2026).
The paper compares them with the finite-element model in Fig. 7C and Appendix F (`../README.md`, section "Channel-die
tests of the printed crown disks").

| File | Content |
|---|---|
| `CrownDisk_A60_A70_A95_0p01ps_4p8mm.xlsx` | The force records as exported by the testing machine: one sheet per test (`Specimen 1` to `Specimen 6`: A60 tests 1 and 2, A70 tests 1 and 2, A95 tests 1 and 2) with the columns platen displacement (labelled "Strain", mm), force (labelled "Standard force", N, positive in compression) and time (s); column E names the crown, the test, the displacement and the rate. The sheets `Parameters` (labels only), `Results` (the time of each test and the machine's specimen entries a0 = 10.5 mm, the disk thickness, and b0 = 5.98 mm, not a dimension of the disks) and `Statistics` (their mean) are the machine's summary |
| `Crown/CrownDisk_<crown>_0p01ps_4p8mm_test<n>.mp4` | A video of each test: front view of the disk in the channel, 30 frames/s, no audio, about 24 s (A60 test 1: 22 s, starting with the platen already about 0.9 mm down). The 640 x 480 pixels are not square (the files are flagged for 16:9 display): the disk spans about 4.8 px/mm across and 6.0 px/mm vertically |

The cell contents and the videos are as received; only the document properties of the workbook that named its author
and its last editor, and the folder where it was saved, were removed (28 Dec 2026). `../crown_channel_figure.py`
(Fig. 7C), `../channel_sm_figure.py` (Fig. S-F2) and `../channel_friction_calibration.py` (the friction calibration,
`../results/channel/friction_calibration.json`) read the workbook; no published script reads the videos. The crown on
the disks is the Columbia University crown logo, used with permission (see the top-level README).
