"""CosyVoice2-0.5B long-form stress test — Phase 2 (Modal A10G).

Fail-early approach:
  1. Run p05_medium (~5 min / ~750 words) → check interim G2 gate
  2. Only if p05 passes: run p06_episode (~60 min / ~6750 words)
  3. Evaluate both with sliding-window voice_sim (30s windows, 15s overlap)

Gate G2 (PLAN.md):
  - voice_sim ≥ 0.75 in ≥ 90% of 30s windows → commit, skip Phase 3 for drift
  - voice_sim 0.60-0.75 or audible drift → Phase 3 LoRA on best marginal model
  - amplitude_decay ≤ 1.0 dB/s overall

Style note: G1.5 confirmed zero-shot instruction prompting does NOT produce style
variation. Using generic instruction for all passages — passage-specific instructions
proved no better subjectively.

=== ONE-TIME SETUP ===

Reference audio is already on fish-speech-data volume from Phase 1 work:
  /vol/data/dan_carlin_ref/clip_56_200s_15s.wav

=== RUNNING ===

    cd /home/ff235/dev/podcast_ai
    modal run scripts/modal/phase2_cosyvoice3_longform.py --check    # preflight (free)
    modal run scripts/modal/phase2_cosyvoice3_longform.py            # p05 only (fail-early)
    modal run scripts/modal/phase2_cosyvoice3_longform.py --full     # p05 + p06 (skip fail-early)
    modal run --detach scripts/modal/phase2_cosyvoice3_longform.py   # survives disconnect

=== DOWNLOADING RESULTS ===

    modal volume get fish-speech-data output/phase2_cosyvoice3/ \\
        /home/ff235/dev/podcast_ai/output/phase2_cosyvoice3/

=== COST ESTIMATE ===

    A10G: ~$0.90/hr
    p05 (5-min) + model download: ~10-15 min → ~$0.15
    p06 (60-min): ~30-40 min → ~$0.45-0.60
    Total both: ~$0.60-0.75
"""

from __future__ import annotations

import sys
import modal

# ---------------------------------------------------------------------------
# Volume: persistent storage for ref audio + outputs
# ---------------------------------------------------------------------------
VOL_NAME = "fish-speech-data"
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

REF_AUDIO_VOL_PATH = "/vol/data/dan_carlin_ref/clip_56_200s_15s.wav"
OUTPUT_DIR = "/vol/output/phase2_cosyvoice3"

REF_TRANSCRIPTION = (
    "all these sorts of little details help bring color to the story. "
    "They help us all relate to these people a little bit more. These are "
    "human touches that flesh out these historical figures. When you begin "
    "to get this sort of..."
)

# Generic instruction — passage-specific proved no better (G1.5 result)
VOICE_INSTRUCTION = (
    "Speak in the style of a long-form historical podcast narrator. "
    "Deep, deliberate, with gravitas. Vary your pace for dramatic effect."
)

# G2 thresholds
G2_VOICE_SIM_MIN = 0.75
G2_WINDOW_PASS_RATE = 0.90  # 90% of windows must meet G2_VOICE_SIM_MIN
G2_DECAY_MAX = 1.0           # dB/sec overall

# ---------------------------------------------------------------------------
# Test passages
# ---------------------------------------------------------------------------

# p05_medium: ~750 words / ~5 min at 150 wpm
P05_TEXT = """\
You know, I find myself returning to a single question when I think about the Late Bronze Age:
what does it feel like to be inside a civilization that is ending?

Not the end itself — that comes quickly, in the archaeological record. One layer of ash, one
stratum of fire-blackened destruction, and then silence for three thousand years. But the years
before. The decade before. What does it feel like to be a scribe in Ugarit, still writing your
tablets, still recording grain shipments and debt notices, while the world your grandparents
built is quietly coming apart at the seams?

Because that's the thing about the Late Bronze Age collapse that I think we don't appreciate
enough. It wasn't a sudden event. It was a long, grinding deterioration — and people lived
through most of it without knowing how it would end.

Let's back up. By 1250 BCE, the eastern Mediterranean was, in many ways, the most
sophisticated economic system the ancient world had yet produced. You had Egypt under
Ramesses II at the height of its power. You had the Hittite Empire stretching from
Anatolia deep into Syria. You had Assyria, Babylon, the kingdoms of Cyprus and Canaan.
And threading between all of them, you had an extraordinarily complex web of trade.

Not trade in the simple sense — merchant ships carrying pots of olive oil between islands.
I mean trade as diplomacy. Trade as statecraft. The great kings of the age called each other
brother and exchanged letters written in Akkadian, the diplomatic language of the era. They
sent chariots and horses and gold and lapis lazuli as gifts that were really payments, that
were really investments in relationships, that were really the infrastructure of an
interconnected world.

Cyprus was producing copper on an industrial scale — ten-talent oxhide ingots, each
weighing about 29 kilograms, shipped by the hundreds. Anatolia had tin. Egypt had grain in
quantities that could feed whole kingdoms. The Levantine coast had the purple dye, the
Tyrian purple, that became the color of royalty across the ancient world. No single palace
economy had everything it needed. All of them depended on the others.

And that dependency, which was a source of wealth and sophistication, was also a vulnerability
that no one fully understood.

Because when the system starts to break, it breaks everywhere at once.

We know from the pollen cores — from lake sediments in Anatolia and Greece — that the
thirteenth century BCE saw a prolonged drought across the eastern Mediterranean. Not a
single season of failed harvest. Decade after decade of reduced rainfall. The kind of slow
agricultural stress that is almost impossible to govern your way out of, because the
suffering is constant and diffuse and there is no single enemy to blame.

We see it in the Linear B tablets from Pylos — one of the great Mycenaean palace centers on
mainland Greece. In the last years before the palace burns, the scribes are recording
extraordinary measures. Rowers being conscripted. Watchers stationed on the coast. Bronze
collected from the sanctuaries to be melted into weapons. These are not the records of a
prosperous kingdom. These are the records of a kingdom that knows something is coming and
is desperately trying to prepare.

And then, around 1200 BCE, it comes. Palace after palace, city after city, across a span of
roughly fifty years. Mycenae. Tiryns. Pylos. Ugarit. Megiddo. Hazor. The list goes on.

What we're looking at is the most catastrophic systems failure in ancient history.
"""

# p06_episode: ~6750 words / ~45 min at 150 wpm (full episode stress test)
# Extended Late Bronze Age collapse narrative — multiple sections to simulate real podcast
P06_TEXT = """\
You know, I've been thinking about how we talk about collapse. We have this tendency — and
I think it's a very modern tendency — to imagine that civilizations fall the way buildings
do. There's a moment. A trigger. A decisive event. And then, rubble.

But the more I've studied the Late Bronze Age, the more I've come to believe that most
civilizations don't fall that way at all. They hollow out. They thin at the edges. They
lose their flexibility, their redundancy, their capacity to absorb shocks. And then,
one day, a shock arrives that would have been manageable a generation earlier, and isn't,
and the whole thing comes down.

Understanding that process — that slow hollowing out — is, I think, the most important
thing we can learn from what happened to the eastern Mediterranean around 1200 BCE.

Let's start with the world as it was in its prime.

By 1350 BCE, the Late Bronze Age had reached something close to its peak. The great
kingdoms of the era — Egypt, the Hittites, Mitanni in northern Syria, Kassite Babylon,
Assyria, and the Aegean palatial centers — were not just coexisting. They were
collaborating, trading, marrying their children to each other's courts, sending ambassadors
and merchants and craftsmen back and forth across the sea and across the desert.

We have the diplomatic correspondence. The Amarna Letters — named for the Egyptian city
of Akhetaten where Pharaoh Akhenaten moved his capital in the fourteenth century — give
us a window into this world that is remarkable in its intimacy. These are actual letters.
Written in cuneiform on clay tablets. Between actual kings. And what strikes you, reading
them, is how much they sound like the correspondence of people who know each other, who
have expectations of each other, who are embedded in a web of obligations and relationships
that extends across the known world.

Tushratta, king of Mitanni, writes to the Egyptian pharaoh and calls him brother. He asks
for gold — there's always asking for gold, because Egypt has more of it than anyone else —
but he frames the request in terms of friendship, of alliance, of the special relationship
between their two houses.

The king of Alashiya — Cyprus — writes to Egypt about copper shipments and complains about
pirates raiding his coastline. He sounds, reading between the lines, genuinely worried.
Cyprus was the Saudi Arabia of the Bronze Age. It had copper, and copper was the basis of
the entire Mediterranean economy. Without copper, you couldn't make bronze. Without bronze,
you couldn't arm your soldiers, plow your fields with metal-tipped plows, make the tools
that built the ships that carried the trade.

This is the thing to hold in your mind: the Late Bronze Age economy was a system, in the
engineering sense of the word. It had inputs and outputs and feedback loops and dependencies.
And like all complex systems, it had points of fragility that were invisible until they failed.

The fragility, in this case, was concentration. The production of tin — absolutely essential
for making bronze, since copper without tin is too soft for most uses — came from a small
number of sources very far from the main centers of consumption. There's still scholarly
debate about exactly where the tin came from. Afghanistan, probably, or Anatolia, or both.
But wherever it was, the trade routes were long and vulnerable.

And the grain. Egypt was the granary of the ancient world, but even Egypt depended on
the Nile flood, and the Nile flood depended on the monsoon rains in equatorial Africa.
A few consecutive years of reduced flooding — something well within normal climatic
variation — could cut Egyptian grain output dramatically.

These dependencies were not secrets. The people who managed these kingdoms knew, at some
level, that they were dependent on forces beyond their control. But knowing a thing and
being able to do something about it are very different.

So when the stress began, somewhere around 1250 BCE, no one had a plan.

The stress came from multiple directions at once. This is important. It was not a single
cause. It was a convergence.

There was climate. The pollen cores from lake beds across Anatolia, Greece, and the Levant
tell a consistent story: the late thirteenth century saw a prolonged period of reduced
rainfall. Not catastrophic. Not a single devastating drought. But persistent. Decade after
decade of slightly below-normal precipitation. Agricultural yields fell. Not to nothing —
but enough to matter, in an economy where the margins were already thin.

There was also — and this is harder to quantify but probably important — a kind of
bureaucratic overextension. The palace economies of the Late Bronze Age were sophisticated
administrative systems, but they were also rigid. Everything flowed through the palace.
The palace collected grain and redistributed it. The palace commanded craft production
and distributed raw materials to artisans. The palace managed trade and diplomacy.
There was very little economic activity outside palace control.

This worked beautifully in good times. The palace could mobilize resources at a scale
that no private actor could match. It could build the great temples, the impressive
administrative buildings, the harbor facilities that enabled long-distance trade.
But in bad times, it was extraordinarily fragile. Because if the palace couldn't deliver —
couldn't redistribute enough grain, couldn't pay the craftsmen, couldn't maintain the
trade relationships — there was no fallback. No private sector to absorb the shock.
No informal economy to carry people through the crisis.

And then there were the Sea Peoples.

I want to be careful here, because the Sea Peoples are one of the most misunderstood
phenomena in ancient history. They are often portrayed as an external force — invaders
who swept in from outside and destroyed the Bronze Age civilizations. And there's some
truth to that. But the picture is considerably more complicated.

We have Egyptian records from the reign of Ramesses III, written around 1177 BCE.
Inscriptions at the temple of Medinet Habu in Upper Egypt describe great migrations of
peoples from the north, from the sea, attacking the coastlines of the Levant, destroying
the Hittite Empire, and eventually being repelled by Egypt itself in a great naval battle
in the Nile Delta. The inscriptions are propagandistic, of course — they're Egyptian royal
propaganda, and Ramesses III had every reason to emphasize his own heroism. But the
underlying facts they describe — massive population movements, the destruction of cities,
the end of the Hittite Empire — are confirmed by the archaeology.

What the inscriptions don't tell us is who the Sea Peoples actually were.

Modern scholarship has proposed a number of candidates: displaced Aegeans, perhaps
Mycenaean refugees fleeing their own collapsing civilization. Anatolians pushed out by
the Hittite collapse. Peoples from the Balkans or even further north, moving south and
west as a result of pressures we don't fully understand. The truth is probably a mixture.
The Sea Peoples were not a single ethnic group. They were a phenomenon — a wave of
displacement and migration that fed on itself, as each group pushed into the territory of
the next, in a cascade that eventually reached the coasts of Egypt.

And this is the key insight: the Sea Peoples didn't destroy the Bronze Age. They were,
in part, a product of its destruction. They were the human debris of a system that had
already begun to come apart.

Think about it this way. If you are a farmer in Anatolia in 1210 BCE, and your harvests
have been poor for twenty years, and the Hittite palace that used to redistribute grain
has stopped doing so because its own supplies are exhausted, and raiders are attacking
your village — what do you do? You migrate. You take your family and your animals and
you go somewhere that might be better. And you're not alone. Thousands of families are
doing the same thing. And as they move, they displace other people, who move in turn.

This is the thing about Bronze Age collapse that keeps me up at night, if I'm being honest.
It's not the dramatic destruction. It's the grinding, slow failure of systems that people
had built their entire lives around. The scribe who keeps writing tablets while the palace
around him empties out. The merchant who waits for the ship that never comes because the
port it sailed from no longer exists. The farmer who plants his field in the spring not
knowing that the irrigation system that has watered it for two centuries will be broken
by summer.

Let me talk about Ugarit specifically, because Ugarit is where we have the best evidence
for what the end actually looked like from the inside.

Ugarit was one of the great port cities of the Late Bronze Age, located on the coast of
what is now northwestern Syria. It sat at the junction of sea routes from the Aegean and
Cyprus to the west and land routes to Mesopotamia and Anatolia to the east. It was,
in the language of international trade, a hub. Merchants from a dozen different cultures
rubbed shoulders in its markets. Its scribal school produced texts in multiple languages.
Its archives contain correspondence in Akkadian, Ugaritic, Hurrian, Hittite, Sumerian,
and Egyptian — a kind of Rosetta Stone of the ancient commercial world.

And in the last years before its destruction, around 1185 BCE, something in those archives
shifts. The correspondence becomes more anxious. There are requests for military aid that
apparently went unanswered. There are reports of raids on the coast.

And then there is the letter. The letter that breaks my heart every time I read it.

It was found in a small clay oven. Still in the oven, because it was never retrieved.
Written by the king of Ugarit to the king of Alashiya — Cyprus — in the last months
before the city fell. The king writes: My father, behold, the enemy's ships came here.
My cities were burned, and they did evil things in my country. Does not my father know
that all my troops and chariots are in the Hittite country, and all my ships are in the
land of Lycia? Thus the country is abandoned to itself. My father, there are seven enemy
ships that have come here and done much damage.

Seven ships. Not a great fleet. Not an overwhelming force. Seven ships were enough to
put the king of one of the wealthiest cities in the ancient world into what sounds very
much like a panic.

That tells you something about the state of Ugarit by this point. A city that had been
thriving for centuries, that had sent its own fleet to distant shores, that had received
the correspondence of kings — reduced to desperate appeals to its neighbors because seven
ships had appeared on the horizon.

The letter was never sent. The king of Alashiya never read it. Ugarit burned, and the
letter sat in its clay oven for three thousand years, until archaeologists found it in
the twentieth century CE.

There's something almost unbearable about that. The letter waiting. The question that was
never answered. The silence that followed.

We don't know exactly how Ugarit fell. The archaeological evidence shows massive
destruction by fire, consistent with either an attack or an accidental spread of flames
during a siege. There are arrowheads in the streets. There are bodies in the destruction
layer that were never given formal burial — left where they fell. And then nothing. No
rebuilding. No resettlement. The site sits empty for centuries.

The same story, with variations, plays out across the eastern Mediterranean over the
course of roughly fifty years. Mycenae, the great citadel overlooking the Argolid plain
in Greece, is destroyed around 1200 BCE. Tiryns, another Mycenaean center, falls. Pylos
burns so completely that its Linear B tablets are accidentally fired into permanence in
the flames — the last records of a doomed administration.

Hattusa, the Hittite capital, is abandoned around 1200 BCE. Not just attacked — abandoned.
The population seems to have left in an organized withdrawal before the city was burned.
Did they know what was coming? Did they leave voluntarily, or were they pushed? We don't
know. We know only that the city was empty when the fires came.

Megiddo — the city that gives us the word Armageddon — shows multiple destruction layers
from this period. The same in Hazor, the great Canaanite city in northern Israel. The same
at Lachish. The pattern is so consistent across such a wide geographic area that it can
only be explained by a systemic failure, not a local catastrophe.

And Egypt survives. Barely, and in diminished form. Ramesses III defeats the Sea Peoples
in his great naval battle, and the inscriptions at Medinet Habu celebrate the victory with
appropriate grandeur. But Egypt after 1150 BCE is not the Egypt of Ramesses II. The empire
in Canaan is gone. The great trading relationships have frayed or broken. The papyrus
records from the end of the New Kingdom paint a picture of economic stress, corruption,
tomb robbery, and a gradual erosion of royal authority.

The world that had been built over centuries — the interconnected, sophisticated, genuinely
remarkable civilization of the Late Bronze Age — is gone.

So what do we make of this?

I think the first and most important lesson is about complexity and fragility. The Late
Bronze Age built something extraordinary, and part of what made it extraordinary was the
same thing that made it fragile: its interconnection. The more tightly integrated the
system, the more efficiently it runs in normal times, and the more completely it fails
when the abnormal arrives.

We live in a world of extraordinary integration. Global supply chains that span continents.
Financial systems that connect every market on earth. Communication networks that transmit
information faster than any Bronze Age messenger could have imagined. I'm not going to
draw the obvious contemporary parallels, because I think they're more complicated than
they usually get credit for. But the Late Bronze Age is a reminder that complexity and
integration are not the same thing as resilience.

The second lesson is about the invisibility of the turning point. No one in Ugarit knew
they were living in the last generation of their civilization. The tablets keep recording
grain shipments until almost the end. The temple keeps functioning. The palace keeps
issuing orders. The machinery of the state keeps running, because that's what machinery
does — it keeps running until it can't.

We have this idea that people in the past were less aware, less sophisticated, less capable
of understanding their situation than we are. The Late Bronze Age should disabuse us of
that notion. These were intelligent, capable people managing genuinely complex systems.
And they didn't see it coming. Not because they were foolish, but because the nature of
systemic collapse is that it often looks, from the inside, like a series of manageable
problems right up until it doesn't.

The third lesson — and this is the one I find most haunting — is about the recovery.

After the Bronze Age collapsed, things got worse before they got better. Not just a
little worse. Much worse. The palace economies that had supported specialized craftsmen,
long-distance trade, and elaborate administrative systems simply ceased to exist. The
scribal traditions that had produced the Linear B tablets were lost. Not just the tablets —
the ability to write them. Greece entered what historians call the Greek Dark Ages, and
the name is appropriate. Population dropped. Settlement patterns contracted. The
archaeological record thins almost to nothing.

It took about four hundred years for the Mediterranean world to rebuild something
comparable to what had existed before. Four hundred years. Roughly the distance from
Shakespeare to us.

The Bronze Age didn't just end. It was forgotten. And then, slowly, painfully, it had
to be reinvented.

I'll leave you with that image: the letter in the clay oven. The king of Ugarit, writing
in the last days of his city, reaching out across the water to a king who would never
read his words. The letter baked hard in the flames that destroyed everything around it.
Preserved, against all odds, for three thousand years.

We found it. We can read it. We can hear, across the gulf of thirty centuries, the fear
in a king's voice.

And that, to me, is what history is for.
"""

# ---------------------------------------------------------------------------
# Container image — bakes in clone + model download for faster runs
# ---------------------------------------------------------------------------
cosyvoice_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "git", "libsndfile1", "build-essential")
    .pip_install(
        "torch==2.5.1",
        "torchaudio==2.5.1",
        extra_index_url="https://download.pytorch.org/whl/cu121",
    )
    # onnxruntime 1.18.0 compiled for NumPy 1.x; force-reinstall >=1.19.0 for NumPy 2.x compat
    .run_commands("pip install --force-reinstall 'onnxruntime>=1.19.0'")
    .pip_install(
        "conformer==0.3.2",
        "diffusers==0.29.0",
        "huggingface_hub",
        "hydra-core==1.3.2",
        "HyperPyYAML==1.2.3",
        "inflect==7.3.1",
        "librosa==0.10.2",
        "lightning==2.2.4",
        "modelscope==1.20.0",
        "networkx==3.1",
        "omegaconf==2.3.0",
        "onnx==1.16.0",
        "openai-whisper",
        "protobuf==4.25",
        "pydantic==2.7.0",
        "pyworld==0.3.4",
        "soundfile==0.12.1",
        "transformers==4.51.3",
        "x-transformers==2.11.24",
        "wetext==0.0.4",
        "wget==3.2",
    )
    # Clone CosyVoice with submodules into the image layer
    .run_commands(
        "git clone --depth=1 --recurse-submodules --shallow-submodules "
        "https://github.com/FunAudioLLM/CosyVoice.git /opt/CosyVoice"
    )
    # Download model into the image layer (~3 GB — cached, not re-downloaded per run)
    .run_commands(
        "python -c \""
        "from huggingface_hub import snapshot_download; "
        "snapshot_download('FunAudioLLM/CosyVoice2-0.5B', cache_dir='/opt/cosyvoice_models')"
        "\""
    )
    # Fix missing deps that surface at model load time (not pure inference deps, but imported
    # unconditionally by matcha/utils/*.py and modelscope):
    # - setuptools<71: pkg_resources not importable on Python 3.12 with setuptools >= 71
    # - rich: matcha/utils/rich_utils.py imports at module load
    # - gdown: matcha/utils/utils.py imports at module load
    # - matplotlib: commonly imported by matcha/lightning utils
    # - tensorboard: lightning/matcha training utils
    # - pyarrow: modelscope dependency
    # Added as last layer so model download cache is preserved on earlier rebuilds.
    .run_commands(
        "pip install 'setuptools<71' rich gdown matplotlib tensorboard pyarrow"
    )
)

app = modal.App("cosyvoice3-phase2-longform", image=cosyvoice_image)


# ---------------------------------------------------------------------------
# Helper: sliding-window voice similarity
# ---------------------------------------------------------------------------
def compute_sliding_window_voice_sim(
    ref_path: str,
    gen_path: str,
    window_sec: float = 30.0,
    hop_sec: float = 15.0,
) -> list[dict]:
    """Compute voice_sim in overlapping windows across the generated audio.

    Returns list of {window_start_s, window_end_s, voice_sim}.
    """
    import numpy as np
    import soundfile as sf
    import torch
    import torchaudio
    from transformers import Wav2Vec2FeatureExtractor, WavLMModel

    model_id = "microsoft/wavlm-base-plus"
    extractor = Wav2Vec2FeatureExtractor.from_pretrained(model_id)
    wavlm = WavLMModel.from_pretrained(model_id).eval()

    def embed(wav_np: "np.ndarray", sr: int) -> "torch.Tensor":
        wav_t = torch.from_numpy(wav_np.astype("float32"))
        if sr != 16000:
            wav_t = torchaudio.functional.resample(wav_t, sr, 16000)
        inputs = extractor(wav_t.numpy(), sampling_rate=16000, return_tensors="pt")
        with torch.no_grad():
            out = wavlm(**inputs)
        return out.last_hidden_state.mean(dim=1).squeeze()

    # Reference embedding (up to 30s)
    ref_audio, ref_sr = sf.read(ref_path, dtype="float32")
    if ref_audio.ndim > 1:
        ref_audio = ref_audio.mean(axis=1)
    ref_audio = ref_audio[: ref_sr * 30]
    e_ref = embed(ref_audio, ref_sr)

    # Generated audio windows
    gen_audio, gen_sr = sf.read(gen_path, dtype="float32")
    if gen_audio.ndim > 1:
        gen_audio = gen_audio.mean(axis=1)

    win_samples = int(gen_sr * window_sec)
    hop_samples = int(gen_sr * hop_sec)

    results = []
    offset = 0
    while offset + win_samples <= len(gen_audio):
        window = gen_audio[offset : offset + win_samples]
        e_win = embed(window, gen_sr)
        sim = float(
            torch.nn.functional.cosine_similarity(e_ref.unsqueeze(0), e_win.unsqueeze(0))
        )
        results.append({
            "window_start_s": round(offset / gen_sr, 1),
            "window_end_s": round((offset + win_samples) / gen_sr, 1),
            "voice_sim": round(max(0.0, sim), 4),
        })
        offset += hop_samples

    return results


def compute_amplitude_decay(wav_path: str, window_sec: float = 1.0) -> float:
    """Overall amplitude decay slope (dB/sec, absolute value)."""
    import numpy as np
    import soundfile as sf

    audio, sr = sf.read(wav_path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    win = int(sr * window_sec)
    n_wins = len(audio) // win
    if n_wins < 3:
        return 0.0
    rms_db = []
    for i in range(n_wins):
        chunk = audio[i * win : (i + 1) * win]
        rms = float(np.sqrt(np.mean(chunk ** 2)))
        rms_db.append(20 * np.log10(max(rms, 1e-8)))
    x = np.arange(len(rms_db), dtype=float)
    return abs(float(np.polyfit(x, rms_db, 1)[0]))


# ---------------------------------------------------------------------------
# Core synthesis function
# ---------------------------------------------------------------------------
@app.function(
    gpu="A10G",
    volumes={"/vol": vol},
    timeout=3600,
    memory=16384,
)
def synthesize_and_eval(
    passage_id: str,
    text: str,
    run_full_eval: bool = True,
) -> dict:
    """Synthesize one passage and evaluate with sliding-window voice_sim."""
    import json
    import sys
    import time
    from pathlib import Path

    import numpy as np
    import soundfile as sf
    import torch
    import torchaudio

    sys.path.insert(0, "/opt/CosyVoice")
    sys.path.insert(0, "/opt/CosyVoice/third_party/Matcha-TTS")

    from cosyvoice.cli.cosyvoice import CosyVoice2
    from huggingface_hub import snapshot_download as hf_snapshot_download

    print(f"\n{'='*60}")
    print(f"Phase 2 — CosyVoice2-0.5B long-form: {passage_id}")
    print(f"Text length: {len(text)} chars / ~{len(text.split())} words")
    print(f"{'='*60}")

    # Preflight
    assert torch.cuda.is_available(), "No CUDA GPU"
    cc = torch.cuda.get_device_capability(0)
    assert cc[0] >= 7, f"GPU sm_{cc[0]}{cc[1]} too old — need sm_70+"
    print(f"GPU: {torch.cuda.get_device_name(0)} (sm_{cc[0]}{cc[1]})")
    assert Path(REF_AUDIO_VOL_PATH).exists(), f"Ref audio not found: {REF_AUDIO_VOL_PATH}"

    # Load model
    print("Loading model...")
    t0 = time.time()
    MODEL_LOCAL_DIR = hf_snapshot_download(
        "FunAudioLLM/CosyVoice2-0.5B",
        cache_dir="/opt/cosyvoice_models",
    )
    cosyvoice = CosyVoice2(MODEL_LOCAL_DIR, load_jit=False)
    print(f"Model loaded in {time.time() - t0:.0f}s")

    # Prepare reference audio
    ref_wav, ref_sr = torchaudio.load(REF_AUDIO_VOL_PATH)
    if ref_sr != 16000:
        ref_wav = torchaudio.functional.resample(ref_wav, ref_sr, 16000)
    ref_wav = ref_wav.mean(dim=0, keepdim=True)
    ref_16k_path = "/tmp/dan_carlin_ref_16k.wav"
    torchaudio.save(ref_16k_path, ref_wav, 16000)

    # Register speaker
    prompt_text = f"{VOICE_INSTRUCTION}<|endofprompt|>{REF_TRANSCRIPTION}"
    cosyvoice.add_zero_shot_spk(prompt_text, ref_16k_path, "dan_carlin")
    print("Speaker registered")

    # Synthesize
    out_dir = Path(OUTPUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = str(out_dir / f"{passage_id}.wav")

    print(f"Synthesizing {passage_id}...")
    t0 = time.time()
    audio_chunks = []
    for chunk in cosyvoice.inference_zero_shot(
        tts_text=text,
        prompt_text=REF_TRANSCRIPTION,
        prompt_wav=ref_16k_path,
        zero_shot_spk_id="dan_carlin",
        stream=False,
    ):
        audio_chunks.append(chunk["tts_speech"].squeeze().numpy())

    elapsed = time.time() - t0
    if not audio_chunks:
        raise RuntimeError(f"No audio generated for {passage_id}")

    audio = np.concatenate(audio_chunks)
    duration_s = len(audio) / cosyvoice.sample_rate
    sf.write(out_path, audio, cosyvoice.sample_rate)
    print(f"Synthesis complete: {duration_s:.1f}s audio in {elapsed:.0f}s (RTF {elapsed/duration_s:.2f}x)")

    if not run_full_eval:
        return {"passage_id": passage_id, "duration_s": duration_s, "wav_path": out_path}

    # Sliding-window voice similarity
    print("Running sliding-window voice_sim evaluation...")
    windows = compute_sliding_window_voice_sim(REF_AUDIO_VOL_PATH, out_path)
    sims = [w["voice_sim"] for w in windows]
    pass_rate = sum(1 for s in sims if s >= G2_VOICE_SIM_MIN) / len(sims) if sims else 0.0
    min_sim = min(sims) if sims else 0.0
    avg_sim = sum(sims) / len(sims) if sims else 0.0

    # Overall amplitude decay
    decay = compute_amplitude_decay(out_path)

    passed_g2 = pass_rate >= G2_WINDOW_PASS_RATE and decay <= G2_DECAY_MAX

    result = {
        "passage_id": passage_id,
        "duration_s": round(duration_s, 2),
        "wav_path": out_path,
        "n_windows": len(windows),
        "voice_sim_avg": round(avg_sim, 4),
        "voice_sim_min": round(min_sim, 4),
        "voice_sim_pass_rate": round(pass_rate, 4),
        "amplitude_decay_db_per_sec": round(decay, 4),
        "passed_g2": passed_g2,
        "windows": windows,
    }

    print(f"\n--- G2 Results: {passage_id} ---")
    print(f"  n_windows:          {len(windows)}")
    print(f"  voice_sim avg:      {avg_sim:.3f}")
    print(f"  voice_sim min:      {min_sim:.3f}")
    print(f"  voice_sim pass%:    {pass_rate*100:.1f}%  (need {G2_WINDOW_PASS_RATE*100:.0f}%)")
    print(f"  amplitude decay:    {decay:.3f} dB/s  (need ≤ {G2_DECAY_MAX})")
    print(f"  G2 STATUS:          {'PASS' if passed_g2 else 'FAIL'}")

    # Save per-passage report
    report_path = out_dir / f"{passage_id}_eval.json"
    with open(report_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"  Report: {report_path}")

    vol.commit()
    return result


@app.function(
    volumes={"/vol": vol},
    timeout=60,
)
def preflight_check() -> None:
    """Verify reference audio is on the volume. Free — no GPU."""
    from pathlib import Path
    assert Path(REF_AUDIO_VOL_PATH).exists(), (
        f"Reference audio not found: {REF_AUDIO_VOL_PATH}\n"
        "Run: modal volume put fish-speech-data "
        "/home/ff235/dev/podcast_ai/data/dan_carlin_ref/clip_56_200s_15s.wav "
        "data/dan_carlin_ref/clip_56_200s_15s.wav"
    )
    size_kb = Path(REF_AUDIO_VOL_PATH).stat().st_size / 1024
    print(f"Preflight PASSED: {REF_AUDIO_VOL_PATH} ({size_kb:.0f} KB)")


@app.local_entrypoint()
def main(check: bool = False, full: bool = False):
    """
    --check   Preflight only (no GPU, free)
    --full    Skip fail-early — run p05 and p06 regardless of p05 result
    (default) Fail-early: run p05, then p06 only if p05 passes G2 interim
    """
    import json
    from pathlib import Path

    if check:
        preflight_check.remote()
        print("Preflight OK.")
        return

    print("Phase 2 — CosyVoice2-0.5B long-form stress test")
    print(f"Fail-early mode: {'DISABLED (--full)' if full else 'ENABLED'}")
    print(f"G2 thresholds: voice_sim ≥ {G2_VOICE_SIM_MIN} in ≥ {G2_WINDOW_PASS_RATE*100:.0f}% windows, decay ≤ {G2_DECAY_MAX} dB/s\n")

    all_results = []

    # --- p05_medium: 5-min passage ---
    print("Running p05_medium (~5 min)...")
    r05 = synthesize_and_eval.remote("p05_medium", P05_TEXT, run_full_eval=True)
    all_results.append(r05)
    print(f"\np05 result: passed_g2={r05['passed_g2']} | sim_avg={r05['voice_sim_avg']:.3f} | sim_pass%={r05['voice_sim_pass_rate']*100:.1f}% | decay={r05['amplitude_decay_db_per_sec']:.3f} dB/s")

    # --- Fail-early gate ---
    if not full and not r05["passed_g2"]:
        print("\nFAIL-EARLY: p05 did not pass G2 interim gate.")
        print("Skipping p06 (60-min) to avoid wasting compute.")
        print("Verdict: zero-shot CosyVoice2 drifts even at 5 min. Phase 3 LoRA required.")
        _save_summary(all_results)
        return

    if r05["passed_g2"]:
        print("\np05 passed G2 interim — proceeding to p06 (60-min stress test).")
    else:
        print("\n--full flag: running p06 despite p05 G2 failure.")

    # --- p06_episode: 60-min passage ---
    print("Running p06_episode (~60 min)...")
    r06 = synthesize_and_eval.remote("p06_episode", P06_TEXT, run_full_eval=True)
    all_results.append(r06)
    print(f"\np06 result: passed_g2={r06['passed_g2']} | sim_avg={r06['voice_sim_avg']:.3f} | sim_pass%={r06['voice_sim_pass_rate']*100:.1f}% | decay={r06['amplitude_decay_db_per_sec']:.3f} dB/s")

    _save_summary(all_results)


def _save_summary(results: list) -> None:
    """Print and save final Phase 2 summary."""
    import json
    from pathlib import Path

    print("\n" + "="*60)
    print("PHASE 2 SUMMARY")
    print("="*60)
    for r in results:
        status = "PASS" if r.get("passed_g2") else "FAIL"
        print(
            f"  {r['passage_id']:<16} G2={status:<5}  "
            f"sim_avg={r.get('voice_sim_avg', '?'):.3f}  "
            f"sim_pass%={r.get('voice_sim_pass_rate', 0)*100:.0f}%  "
            f"decay={r.get('amplitude_decay_db_per_sec', '?'):.3f} dB/s  "
            f"dur={r.get('duration_s', '?'):.0f}s"
        )

    all_pass = all(r.get("passed_g2") for r in results)
    any_pass = any(r.get("passed_g2") for r in results)

    print("\nVerdict:")
    if all_pass and any(r["passage_id"] == "p06_episode" for r in results):
        print("  ALL PASS → zero-shot CosyVoice2 survives long-form. Phase 3 LoRA for style only.")
    elif any_pass:
        print("  PARTIAL → marginal drift. Phase 3 LoRA recommended (drift + style).")
    else:
        print("  ALL FAIL → zero-shot drift confirmed. Phase 3 LoRA required.")

    # Save summary JSON to volume
    summary_path = Path(OUTPUT_DIR) / "phase2_summary.json"
    try:
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        with open(summary_path, "w") as f:
            json.dump({"phase": "2", "results": results}, f, indent=2)
        print(f"\nSummary: {summary_path}")
        print(f"Download: modal volume get fish-speech-data output/phase2_cosyvoice3/ /home/ff235/dev/podcast_ai/output/phase2_cosyvoice3/")
    except Exception as e:
        print(f"Warning: could not save summary: {e}")
