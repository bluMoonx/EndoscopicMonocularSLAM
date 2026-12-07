# Methods card. What Argus does, step by step, and what each procedure word means

Companion to NUMBERS_CARD.md. That file holds the figures. This file holds the machinery.
This is the card to have open while rewriting the deck and the app text in your own words.

---

## The overall process, in order

Argus takes an ordinary colonoscopy video, one camera and nothing else, and turns it into a 3D
map of the colon wall with the unexamined parts marked. Every frame of video goes through the
same chain:

**Step 1. Glare mask.** Colon walls are wet, so the scope's light bounces back as white
specular highlights. These pixels carry no real surface information and poison everything
downstream. The first stage finds them and masks them out so later stages ignore them.

**Step 2. Depth estimation.** A neural network (Depth Anything v2, fine-tuned on colonoscopy
data) looks at the single 2D frame and predicts how far away every pixel is. This is the step
that replaces the stereo camera or depth sensor a colonoscope does not have. Fine-tuning on
colon imagery is what moved depth accuracy from 68 percent to the 92 to 99.7 percent range.

**Step 3. Tracking (visual odometry).** By comparing each frame to the previous ones, the
tracker estimates how the camera moved: forward, back, turning. It matches identifiable points
between frames and solves for the motion that explains how those points shifted. Version 2
weights those matches with a Huber loss inside the solver (the in-loop Huber kernel), so a few
bad matches cannot drag the answer away. The output is a camera pose for every single frame.

**Step 4. TSDF fusion.** Each depth map is one view of the wall. Fusion merges all of them,
placed using the camera poses from step 3, into a single 3D surface. TSDF stands for truncated
signed distance function: space is divided into small voxels, and each voxel stores its
distance to the nearest surface (positive outside the wall, negative inside, truncated so only
voxels near the surface matter). Every new frame updates the voxels it can see, and averaging
across hundreds of frames cancels out the noise of any single depth map. The surface where the
stored distance crosses zero is the reconstructed colon wall.

**Step 5. Coverage counting.** The reconstructed wall is divided into patches. A patch counts
as adequately inspected only if the camera saw it close enough, straight-on enough, and for
long enough. Patches that never meet that bar are the blind spots. This is the output that
matters clinically: not the pretty 3D model, but the list of wall regions the camera never
properly examined.

**Step 6. Report.** Coverage percent, the blind-spot map painted onto the 3D model, and the
procedure report card. In the live demo, pressing B is this step happening in front of you.

---

## Procedure words, one at a time

**Fine-tuning.** Taking a network already trained on millions of ordinary images and training
it a little more on colonoscopy images, so it adapts to the domain without needing millions of
colon images. This project fine-tuned the depth model on C3VD phantom data.

**LOSO (leave-one-sequence-out).** The fine-tuned model is tested on a video sequence that was
held out of training entirely. Train on all sequences but one, test on the held-out one, rotate.
This proves the model learned colons in general, not the specific videos it saw.

**Ablation.** Remove or swap one component of the pipeline, rerun the whole evaluation, and
measure what changed. If removing the glare mask makes tracking worse, the ablation proves the
glare mask was earning its place. Ablations are how the project attributes results to specific
design choices instead of guessing.

**Baseline.** An existing method run on the same data for comparison. The main baselines were
ORB-SLAM3 (the standard feature-based SLAM system), DSO, and a deliberately dumb constant-point
baseline that predicts no motion at all. A result only means something relative to a baseline.

**Phantom vs in-vivo.** Phantom means a physical model of a colon filmed with a real camera
(C3VD dataset), which comes with ground truth: the true camera path and true 3D shape are
known, so error can be measured exactly. In-vivo means real patient footage (Hamlyn,
HyperKvasir), which has no geometric ground truth, so only things like the polyp detector can
be scored there. The project measures accuracy on phantoms and demonstrates operation in-vivo,
and says so plainly.

**Frozen test.** A test dataset that is locked before any tuning happens and never used for
development decisions. You get one read of it. This prevents the quiet cheating where a model
is tuned until it happens to fit the test set.

**Pre-registration.** Writing down the success criteria, in a committed file, before running
the experiment. Either the result meets the bar that was set in advance or it does not, and
both outcomes get published to the record. This is what makes a win mean something: the target
was not moved after the shot.

**Campaign.** A named, pre-registered batch of experiments attacking one question, for example
Campaign D on tissue deformation. The project ran campaigns lettered up to I.

**Iteration record (23 / 2 / 2).** Twenty-three recorded attempts to improve the system, of
which 2 were adopted into the pipeline and the rest rejected for not meeting their
pre-registered bars; separately, 2 earlier claims were retracted after internal checks caught
errors. The record is closed and published in ITERATION_HISTORY.md.

**Gate.** A pass or fail condition written into a judge script, for example G1 dense recall
must beat the old protocol, G2 false alarms must not grow past a cap, G3 the Fisher p-value
must clear 0.05. The script, not the human, declares the verdict.

**Red team.** A deliberate attempt to break your own result. The project ran 15 adversarial
checks on the headline numbers, for example verifying two independent alignment algorithms
(Horn and Umeyama) agree, and all 15 passed.

**Retraction.** Publicly withdrawing a number you previously reported, because you found the
error yourself. The project retracted 2, including an early 150 mm full-withdrawal figure that
a silent tracking divergence had corrupted. The divergence guard added afterward is why the
current figures are trustworthy.

**Divergence guard.** A runtime check that detects when tracking has silently gone wrong
(the estimated motion stops being consistent with what the frames show) instead of letting a
broken run contaminate an average.

---

## Metric words, one line each

**ATE (absolute trajectory error).** Average distance between the estimated camera path and
the true path, after optimal alignment. Headline: 0.42 mm on phantom.

**Chamfer distance.** Average distance between the reconstructed 3D surface and the true
surface, measured both directions. Headline: 1.3 to 2.4 mm.

**Delta < 1.25.** Fraction of pixels whose predicted depth is within 25 percent of the true
depth. The standard depth-accuracy score. Headline: 92 to 99.7 percent after fine-tuning.

**Dice.** Overlap score between the predicted polyp outline and the labeled one, 1.0 is
perfect. Headline: 0.96.

**Fisher's exact test.** The statistical test used on the clinical-clip counts: given the 2x2
table of flagged vs not-flagged on polyp clips vs control clips, how likely is a split this
lopsided by pure chance? Headline: p = 0.0012.

---

*Headline numbers and the full figure list live in NUMBERS_CARD.md. The full experiment ledger
lives in ITERATION_HISTORY.md.*
