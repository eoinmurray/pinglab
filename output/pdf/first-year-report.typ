// Cambridge Engineering first-year report: A4 portrait, 11pt, 1.5 spacing.
#set document(
  title: "Investigating the Functional Role of Gamma Oscillations in the Brain",
  author: "Eoin Murray",
  keywords: ("gamma oscillations", "PING", "spiking neural networks", "first-year report"),
)
#set page(paper: "a4", margin: 25mm, numbering: "1", number-align: center)
#set text(font: "Times New Roman", size: 11pt, lang: "en", region: "GB",
  top-edge: 0.8em, bottom-edge: 0.2em)
// Times New Roman's measured 0.8em line metrics plus 0.7em leading give 16.5pt baselines.
#set par(leading: 0.7em, spacing: 1.2em, justify: true)
#set heading(numbering: none)
#show heading.where(level: 1): set text(size: 16pt, weight: "bold")
#show heading.where(level: 2): set text(size: 13pt, weight: "bold")
#show heading: set block(above: 1.2em, below: 0.6em)
#set math.equation(numbering: "(1)")
#show math.equation: set text(font: "New Computer Modern Math")
#show footnote.entry: set text(size: 10pt)
#show raw: set text(font: "Menlo", size: 11pt)
#show link: set text(fill: rgb("203d59"))
#set list(indent: 1.2em, body-indent: 0.5em, spacing: 0.5em)
#set enum(indent: 1.2em, body-indent: 0.5em, spacing: 0.5em)
#set table(inset: 6pt, stroke: 0.4pt + rgb("cccccc"), align: left)
#show table.cell: set par(justify: false)
#show table.cell: set text(hyphenate: false)
#show table.cell.where(y: 0): set text(weight: "bold")

#let figure-ratios = (
  "assets/figure-09-relative-phase.svg": 1.3291428571428572,
  "assets/figure-07-circuit.svg": 1.2230710466004584,
  "assets/figure-10-contrast-examples.svg": 2.1576994434137293,
  "assets/figure-05-firing-rates.svg": 3.714723926380368,
  "assets/figure-12-contrast-sweep.svg": 1.3291428571428572,
  "assets/figure-11-contrast-rasters.svg": 2.8091787439613527,
  "assets/figure-06-continuous_stream_compound.png": 1.5,
  "assets/figure-08-rasters.svg": 2.8091787439613527,
  "assets/figure-03-turnon_maps_compound.svg": 1.7777777777777777,
  "assets/figure-01-classifier-circuit.svg": 1.7210084033613446,
  "assets/figure-02-overview_compound.svg": 1.507760532150776,
  "assets/figure-13-binding-task-inputs.svg": 2.526315789473684,
  "assets/figure-14-prediction-patches.svg": 2.0425531914893615,
  "assets/figure-04-results_compound.svg": 1.6873449131513647,
)

#let report-figure(id, path, caption) = block(breakable: false, above: 1em, below: 1em)[
  #align(center)[
    #layout(size => image(path, width: calc.min(size.width, 135mm * figure-ratios.at(path))))
  ]
  #v(0.6em)
  #caption
  #label(id)
]

#let report-table(id, body, caption) = block(breakable: false, above: 1em, below: 1em)[
  #body
  #v(0.6em)
  #caption
  #label(id)
]

#let proposal-card(header, body) = block(
  breakable: true, inset: 10pt, above: 1em, below: 1em,
  stroke: 0.5pt + rgb("c5cbd0"), fill: rgb("f7f8f9"), radius: 3pt,
)[
  #block(sticky: true, breakable: false)[#header]
  #body
]

#page(numbering: none)[
  #align(center)[
    #v(34mm)
    #text(size: 24pt, weight: "bold")[Investigating the Functional Role of Gamma Oscillations in the Brain]
    #v(14mm)
    #text(size: 15pt)[First-Year PhD Report]
    #v(18mm)
    #text(size: 14pt)[Eoin Murray]
    #v(6mm)
    Department of Engineering \
    University of Cambridge
    #v(18mm)
    December 2026
  ]
]

#counter(page).update(1)
#set page(numbering: "i")
#outline(title: [Contents], depth: 2)
#pagebreak()
#counter(page).update(1)
#set page(numbering: "1")

= AI use disclosure
<ai-use-disclosure>
AI agents drafted, rewrote, restructured and condensed this report, including scientific exposition. The author specified meaning, directed revisions, corrected wording and interpretation, and repeatedly reviewed the text, including paragraph by paragraph. The author exercised editorial judgment over retained material and, following review and approval, endorses the final scientific account and takes responsibility for its accuracy, claims, citations and conclusions.

= 1. Introduction
<1-introduction>
The effect of a neural signal depends on the state of the cells receiving it. Gamma oscillations---rhythmic changes in population activity, commonly around 30--90 Hz---can arise from interactions between excitation and inhibition \[#link(<ref-8>)[8]\]. These interactions create recurring periods of greater and lesser responsiveness, so a signal's influence can depend on when it arrives. This makes gamma a candidate mechanism for coordinating information flow between neural populations \[#link(<ref-36>)[36]\]. This PhD asks whether rhythmic excitation--inhibition interactions have concrete functional roles in the computation of the brain. The engineering aim is to identify when feedback timing provides useful control over information flow and activity in a task-performing system.

The first-year work examines two practical consequences of rhythmic feedback: its effect on the activity needed for recognition, and its ability to select between competing inputs. Digit-classification experiments compare accuracy and spiking in networks with and without excitatory--inhibitory feedback. A separate set of relay experiments asks whether a cue can favour one of two simultaneous inputs at a shared receiving population. The remaining programme builds on these models to test which computational effects depend on relative timing and how far they extend across tasks.

The PhD will develop this work through three linked objectives:

+ Measure how excitatory--inhibitory feedback affects task accuracy, spiking activity and robustness to changes in input strength and duration.
+ Determine whether receivers use relative spike timing to select between simultaneous learned inputs, separating timing effects from changes in firing rates and inhibition.
+ Establish which findings generalise across tasks and independent networks, and derive testable predictions about when perturbing timing should change performance.

Section 2 develops the biological motivation for these objectives, reviewing gamma's proposed mechanisms and functions and identifying gaps that the models can address. Section 3 describes how those questions are translated into circuits, learning procedures and measurements. Section 4 presents the completed classification studies and their limits. Section 5 brings together the fixed-relay results and the ongoing development of learned selective communication, showing how classification and input selection are being combined. Section 6 develops the prospective experiments arising from the remaining questions and prioritises them within a timetable leading to submission at the end of 2028. The report closes with the expected scientific contribution of that programme.

= 2. Background and literature review
<2-background-and-literature-review>
== 2.1 Brief history of gamma
<21-brief-history-of-gamma>
In 1938, Jasper and Andrews described occasional 35--45 Hz "gamma waves" in human electroencephalographic (EEG) recordings of electrical activity through scalp electrodes. They considered these too irregular for systematic analysis \[#link(<ref-1>)[1]\], recognising gamma before its mechanisms or functions were understood.

Di Prisco and Freeman (1985) \[#link(<ref-2>)[2]\] studied gamma activity while rabbits performed a learned smell-discrimination task. The rabbits learned to lick for an odour paired with water and to withhold licking for an unrewarded odour. The researchers used 64 electrodes to record bursts of activity at 40--80 Hz in the olfactory bulb, a brain structure involved in processing smells. They measured how burst strength varied across recording sites. These patterns changed during sniffing and odour discrimination, although the first burst after an odour arrived did not reliably show these changes. Burst strength often decreased. The study linked gamma's spatial organisation and timing to learned sensory behaviour, without establishing a reliable signal of odour identity.

Gray and colleagues (1989) \[#link(<ref-3>)[3]\] recorded spikes---the brief electrical pulses produced by neurons---at separated sites in cats' primary visual cortex (V1), an early stage of visual processing. The neurons at each site responded to a different part of the visual field, called their receptive field. When one moving bar crossed both receptive fields, the two populations tended to fire together in a gamma rhythm. This motivated temporal binding: coordinated timing might help the brain treat separately represented parts as belonging to one object. Establishing that function would require showing that perception depends on the coordination.

Fries and colleagues (2001) \[#link(<ref-4>)[4]\] asked whether gamma activity changes with attention when the visual input stays the same. Macaques viewed an unchanged display while attention was directed to different stimuli. The researchers recorded in visual area V4, measuring spikes and local field potentials (LFPs). LFPs are voltage fluctuations measured outside neurons, reflecting electrical currents flowing through the surrounding tissue. Neurons responding to the attended stimulus showed stronger synchronisation at gamma frequencies. Because the display was unchanged, this linked gamma timing to the animal's selection of relevant input. It did not establish that gamma caused the selection.

Research since 2001 has identified circuit mechanisms for generating gamma, including feedback involving different types of inhibitory neuron \[#link(<ref-7>)[7], #link(<ref-10>)[10]\]. It has also begun to test whether gamma timing matters for behaviour. Drebitz and colleagues (2025) electrically triggered brief groups of spikes in macaque visual cortex. Their effects on receiving neurons and performance in an attention task depended on when the spikes arrived within the receiver's gamma cycle \[#link(<ref-31>)[31]\]. Karimian and colleagues (2026) showed that a model of gamma synchrony predicted human performance and learning in a visual grouping task, although gamma was not directly measured or manipulated in the participants \[#link(<ref-50>)[50]\]. These advances support specific functional hypotheses, while leaving their generality open. Coordinated activity can also follow communication already taking place, so synchronisation alone does not demonstrate a computational benefit \[#link(<ref-30>)[30]\]. The remaining challenge is to establish which circuit mechanisms support which computations while separating timing effects from other changes in activity.

== 2.2 Gamma theories
<22-gamma-theories>
Gamma activity has been recorded in many brain regions, including the neocortex, hippocampus, entorhinal cortex, olfactory bulb and amygdala \[#link(<ref-8>)[8]\]. A similar frequency does not imply that the rhythm is generated in the same way everywhere. Different types of neuron, patterns of connection and inputs can produce rhythms in the gamma range. The accounts below explain how interactions between excitatory (E) and inhibitory (I) cells can generate these rhythms.

These accounts distinguish excitatory (E) cells, which generally make their targets more likely to fire, from inhibitory (I) cells, which suppress or constrain firing. Cortical and hippocampal pyramidal cells (E) release glutamate, a chemical messenger. On target cells, glutamate activates receptor proteins such as AMPA receptors, which open channels carrying fast excitation. Many local inhibitory neurons, called interneurons (I), release gamma-aminobutyric acid (GABA). The rise and decay of inhibition through GABA#sub[A] receptors help set gamma timing \[#link(<ref-8>)[8]\]. Interneurons also differ in where they act. Parvalbumin interneurons (I) often inhibit pyramidal cell bodies and nearby regions, giving them strong control over spike timing \[#link(<ref-9>)[9]\]. Somatostatin interneurons (I) target dendrites, the branches receiving much of a neuron's input, and support visual gamma under some stimuli \[#link(<ref-10>)[10]\]. Which cells sustain the rhythm therefore depends on the circuit and input.

Two widely used accounts are pyramidal--interneuron network gamma (PING) and interneuron network gamma (ING). Both use inhibition to coordinate firing. They differ in whether repeated firing by excitatory pyramidal cells is needed to sustain the rhythm: PING requires the excitatory--inhibitory feedback loop, whereas ING can be generated within the inhibitory population.

In PING, a group of excitatory pyramidal cells fires and excites inhibitory interneurons. Those interneurons then suppress further pyramidal firing. As inhibition decays, cells that still receive enough excitation can fire again and start the next cycle. Each group of closely timed spikes is called a volley. The cycle's duration depends on how quickly inhibition decays, the delays in transmitting spikes, and how readily cells respond to input. A population rhythm does not require every cell to fire on every cycle: different cells can contribute on different cycles, allowing individual firing to remain irregular while the population oscillates.

In ING, inhibitory interneurons receive enough excitation to fire without needing a new pyramidal volley on each cycle. Their spikes inhibit one another. As this inhibition decays, the interneurons recover and can fire again, producing the next population volley. Pyramidal cells may follow the rhythm by firing at a preferred phase, meaning a position within each cycle, even though they are not driving it. This consistent timing relationship is called phase locking. Wang and Buzsáki (1996) \[#link(<ref-13>)[13]\] demonstrated this mechanism in a model with suitable input, connectivity and synaptic timing. Rhythmic pyramidal firing alone therefore cannot distinguish PING from pyramidal cells following an ING rhythm.

Evidence for PING comes from both models and experiments. Börgers and Kopell (2003) \[#link(<ref-5>)[5]\] showed that a model network could maintain coordinated firing even when each neuron connected to only a subset of the others, with connections chosen randomly. Mann and colleagues (2005) \[#link(<ref-6>)[6]\] studied living slices of rat hippocampus treated with carbachol, a drug that activates acetylcholine receptors and induces sustained gamma oscillations in this preparation. This allowed the researchers to investigate how the slice's local circuitry generates the rhythm. Using electrode arrays, imaging and recordings from individual neurons, they identified rhythmic inhibition around pyramidal cell bodies. Synchronised interneuron firing required local excitatory feedback through AMPA receptors. This dependence on excitation supports the PING account in that preparation.

Sohal and colleagues (2009) \[#link(<ref-7>)[7]\] tested feedback more directly in mouse cortical slices. They supplied excitation to pyramidal cells without imposing a regular input rhythm. When a pyramidal cell fired, its spike triggered a light pulse that activated inhibitory interneurons. These interneurons expressed a light-sensitive protein, allowing light to control their activity, a technique called optogenetic stimulation. They also expressed parvalbumin, a marker of a major class of fast-spiking interneurons. Closing this feedback loop produced a gamma-frequency peak in the spectrum of pyramidal firing. The experiment shows how excitation--inhibition feedback can produce rhythmic output from a non-rhythmic input.

A neuron's responsiveness also depends on the electrical properties of its membrane. Ion channels control how readily current flows across that membrane; this is described by their conductance. Some channels favour bursts of spikes or responses at particular frequencies \[#link(<ref-8>)[8]\]. These properties influence which neurons take part in an oscillation and the timescales on which they respond. Explaining a population rhythm also requires the interactions that coordinate activity across cells.

Neurons can also communicate through direct electrical connections called gap junctions, which allow current to flow between cells. These connections can help interneurons synchronise alongside the effects of chemical inhibition \[#link(<ref-9>)[9]\]. A real circuit can therefore contain several routes to coordinated activity. PING, ING and other synchronising mechanisms may operate together, with their relative importance changing according to the circuit and its operating conditions \[#link(<ref-14>)[14]\].

Whether the feedback loop produces gamma also depends on connection strength. A synapse is a connection between neurons, and its weight describes how strongly a spike influences the target. E→I weights set how strongly excitatory cells drive inhibitory cells to fire; I→E weights set how strongly that inhibition feeds back onto excitatory cells. Appropriate fixed weights and continuing input can sustain PING: the weights themselves do not need to change on each cycle. In Börgers and Kopell's sparse-network model \[#link(<ref-5>)[5]\], increasing E→I strength improved synchronisation, whereas increasing I→E strength did not give the same benefit.

A further question is how a circuit obtains suitable connection strengths. Models can use physiological measurements, tune weights to obtain a desired behaviour, or let weights change through activity-dependent learning, called synaptic plasticity. Froemke and colleagues (2007) \[#link(<ref-11>)[11]\] observed changes in how auditory-cortical neurons responded to sounds: excitatory tuning changed first, followed by inhibitory changes over hours. A modelling study showed that inhibitory plasticity can adjust weights so that excitatory and inhibitory effects approximately balance \[#link(<ref-12>)[12]\]. However, its neurons fired irregularly without a strong shared rhythm. Establishing excitation--inhibition balance therefore does not by itself establish or maintain PING.

== 2.3 Proposed functional roles
<23-proposed-functional-roles>
The mechanisms above explain how a rhythm can arise. A functional theory must also explain what it contributes to a task. Proposed roles include reducing the spiking needed for a computation, selecting relevant signals, keeping object features associated, changing sensitivity to input, and organising prediction, memory or learning. These are different demands: a circuit might need to choose which input reaches a receiver, preserve which features belong together, or retain information until it is needed. Sections 4--6 develop these ideas through completed studies, ongoing work and proposed tests. In each case, the question is whether spike timing helps the circuit perform the task after accounting for changes in firing rates, inhibition and responsiveness.

Fries' communication-through-coherence (CTC) hypothesis (2005; 2015) proposes that coordination between populations can make communication more effective \[#link(<ref-36>)[36], #link(<ref-17>)[17]\]. Here, coherence refers to a consistent relationship between oscillating signals at a particular frequency. Consider one population sending spikes to another. In a PING receiver, inhibition rises and decays during each cycle, creating periods when incoming excitation is more or less likely to trigger firing. If a sender's spike volley arrives during a more responsive period, it can have greater influence than if it arrives during strong inhibition. The same number of incoming spikes could therefore have different effects depending on their timing. This gives a concrete computational claim to test: whether coordination changes how effectively an input influences the receiving population.

== 2.4 Outstanding gaps
<24-outstanding-gaps>
Identifying gamma's causal contribution is difficult. Gamma-band power can reflect irregular, aperiodic fluctuations rather than stronger oscillation \[#link(<ref-29>)[29]\]. Coherence, a consistent frequency-specific relationship between signals, can follow existing communication \[#link(<ref-30>)[30]\]. Inhibitory manipulations also alter rates and responsiveness. Drebitz and colleagues (2025) \[#link(<ref-31>)[31]\] found phase-dependent behavioural effects of receiver perturbation. Such timing-specific interventions help, but testing naturally occurring coordination still requires controls for accompanying activity changes.

PING and ING simplify neuronal diversity, wiring and spatial arrangement. Somatostatin-dependent visual gamma shows that inhibition beyond parvalbumin populations matters \[#link(<ref-10>)[10]\]. Timing-based communication must also tolerate delays, frequency changes and competing signals \[#link(<ref-18>)[18]\]. Models should test whether useful coordination can be learned and maintained under changing task demands.

Tests must specify the represented information and its downstream use, matching rhythmic and asynchronous networks' training, resources and inputs while controlling rates and inhibition. Tasks may favour different activity patterns \[#link(<ref-16>)[16]\]; evaluation therefore needs accuracy, robustness, response time and resource costs. Fewer spikes do not establish lower energy use. These simulations address defined tasks; broader biological and evolutionary claims need further evidence.

= 3. Methods
<3-methods>
To investigate the gaps identified in Section 2, the models must connect neuronal timing to represented information and task performance. This requires three linked steps: specify how the circuit generates activity, define how that activity produces a task response, and record enough of the internal dynamics to interpret the result. The following sections develop that procedure, from the choice of a spiking model and circuit architecture through classifier training to implementation and measurement. The fixed relay in Section 5.1 uses the same form of cell dynamics while keeping all weights fixed.

== 3.1 Simulation
<31-simulation>
Simulation makes these steps explicit: cells, connections and update rules determine the activity from which task outputs are computed. This permits controlled interventions, such as shifting spike times while preserving spike counts, and observing their effects on both activity and performance. Biological recordings constrain the model assumptions, while simulations generate predictions that distinguish competing explanations \[#link(<ref-32>)[32]\].

Testing these predictions requires a model that retains individual spike times. Spiking neural networks (SNNs) represent individual spikes and their effects on excitation, inhibition and transmission delays. The integrate-and-fire cells used here accumulate input until their voltage reaches a threshold, then emit a spike \[#link(<ref-33>)[33]\]. This permits study of PING recruitment, inhibitory recovery and downstream effects. Population-rate models can also produce rhythms, but individual spikes must be represented to test when those spikes influence a receiver.

Reproducing gamma demonstrates that a model's specified interactions are sufficient to generate the rhythm under its assumptions. Establishing that biological circuits use the same mechanism requires comparison with experiments. Within the model, timing interventions are interpreted alongside changes in rates, inhibition and responsiveness. Because the numerical integration method and timestep can themselves affect spike timing and network dynamics \[#link(<ref-34>)[34]\], the circuit equations and update order are specified next.

​<methods-circuits>

== 3.2 Circuits
<32-circuits>
The reported circuit comparisons use conductance-based neurons: a synaptic input changes conductance, and the resulting current depends on the target cell's voltage. In the classifier, external input drives excitatory (E) cells, which recruit inhibitory (I) feedback and project to a readout that predicts the digit. #link(<classifier-circuit>)[Figure 1] shows the input→E, E→I, I→E and E→readout pathways. These classifiers have no E→E or I→I connections. "Loop-on" retains the reciprocal E→I and I→E pathways; "loop-off" removes both. Each hidden E or I cell, between input and readout, is represented by one membrane voltage.

#report-figure("classifier-circuit", "assets/figure-01-classifier-circuit.svg", [
#strong[Figure 1. Classifier architecture with reciprocal feedback.] X denotes input spike channels, E excitatory neurons, I inhibitory neurons and R the ten-class spiking readout. Arrows show directed projections; the bar-ended I→E path is inhibitory. Input→E and E→readout weights learn, while E→I and I→E feedback remains fixed in the reported classifier comparisons. Loop-off removes both feedback directions. E→E and I→I connections are absent. Weight subscripts identify target then source. Illustrative SNNLab schematic of the architecture described here.
])
The spatial relay in Section 5.1 uses the same form of cell dynamics, with within-population recurrence and spatially structured connections added to study competition between inputs. The following membrane and synaptic equations describe these common dynamics; classifier training is introduced afterwards.

For each hidden neuron, synaptic currents change the membrane voltage while the leak current draws it towards rest. The conductance-based leaky integrate-and-fire model expresses this current balance as

​<circuit-membrane>

#block[
#block[
$ C_m frac(upright(d) V, upright(d) t) = - g_L\(V - E_L\)- g_E\(V - E_E\)- g_I\(V - E_I\). $
]
]
Here, $V$ is membrane voltage, $t$ time, $C_m$ capacitance (charge required for voltage change), and $g_L$ leak conductance. Excitatory and inhibitory conductances $g_E$ and $g_I$ vary; $E_L$, $E_E$ and $E_I$ are reversal potentials, where each current vanishes and changes direction. Voltages are in mV, time in ms, capacitance in nF and conductances in µS, giving every term nA in #link(<circuit-membrane>)[Equation 1]. The synaptic terms $g_E\(V - E_E\)$ and $g_I\(V - E_I\)$ retain voltage dependence and increased conductance from channel opening.

#link(<circuit-membrane>)[Equation 1] describes the voltage between spikes. At threshold $V_(upright(t h))$, a neuron spikes and resets to $V_(upright(r e s e t))$ (both mV). It is held there for a refractory period $tau_(upright(r e f))$ ms, preventing further spikes while conductances continue changing. This represents spike timing without the action-potential waveform \[#link(<ref-33>)[33]\].

To complete this cell model, incoming spikes must be converted into conductance changes. Each arrival increases a target's conductance, which then decays exponentially by a fixed fraction per equal time interval. The decay helps determine how long excitation influences the cell and how quickly it recovers from inhibition. "Presynaptic" denotes sender and "postsynaptic" target. The target's discrete update is

​<circuit-synapses>

#block[
#block[
$ g_x\[k + 1\]= g_x\[k\]exp #h(-0.167em) (- frac(Delta t_(upright(s i m)), tau_x)) + sum_j w_(x j) s_j\[k\]\,#h(2em) x in { E\,I } . $
]
]
Here, $k$ indexes updates, $Delta t_(upright(s i m))$ is the timestep (ms), and $x$ denotes excitatory or inhibitory conductance regardless of target population. The decay time $tau_x$ is in ms, $w_(x j)$ the non-negative increment from sender $j$ in µS, and $s_j\[k\]in { 0\,1 }$ its spike-arrival indicator. Decay retains prior conductance; the sum adds arrivals. Excitatory and inhibitory timescales represent fast AMPA and GABA signalling. Conductances decay before spikes are added, then exponential-Euler voltage integration holds them fixed. External spikes enter before the current voltage update; newly emitted recurrent spikes reach the partner on the next update.

The synaptic update also requires a value for each connection strength. E→I and I→E weights are drawn separately from normal (Gaussian) distributions, allowing independent control of how strongly E cells recruit inhibition and how strongly it feeds back:

​<circuit-weights>

#block[
#block[
$ X_(i j) tilde.op cal(N)\(mu_(upright(i n i t))\,sigma_(upright(i n i t))^2\)\,#h(2em) w_(i j) = frac(max\(0\,X_(i j)\), N_(upright(p r e))) . $
]
]
Weight subscripts identify target then source: $i$ denotes target, $j$ sender, and $N_(upright(p r e))$ sender-population size. Draw $X_(i j)$, mean $mu_(upright(i n i t))$, standard deviation $sigma_(upright(i n i t))$ and weight $w_(i j)$ are in µS. Negative draws are clamped to zero and divided by $N_(upright(p r e))$\; reversal potentials determine excitation or inhibition. Classifier input weights receive the same treatment, then independent zeroing with probability 0.95. Dividing retained weights by 0.05 preserves expected post-clamping summed input, not each network's exact value. Zeroing occurs only initially; trainable zeros may become positive.

#link(<circuit-constants>)[Table 1] collects the cell and synapse constants for the reference classifier and spatial relay. Their capacitance, leak conductance and voltage settings agree; refractory periods and some synaptic decay times differ. Population sizes and weight-distribution parameters vary between experiments.

#report-table("circuit-constants", [
#block[
#figure(
  align(center)[#table(
    columns: (24%, 12%, 18%, 36%, 10%),
    align: (left,center,center,left,center,),
    table.header([Constant], [Symbol], [Reference classifier], [Spatial relay], [Unit],),
    table.hline(),
    table.cell(colspan: 5)[Simulation],
    table.hline(),
    [Integration timestep], [$Delta t_(upright(s i m))$], [0.10], [0.10], [ms],
    table.cell(colspan: 5)[Neuron constants],
    table.hline(),
    [Membrane capacitance], [$C_m$], [1.0 / 0.50], [1.0 / 0.50], [nF],
    [Leak conductance], [$g_L$], [0.050 / 0.10], [0.050 / 0.10], [µS],
    [Leak reversal potential], [$E_L$], [-65], [-65], [mV],
    [Excitatory reversal potential], [$E_E$], [0.0], [0.0], [mV],
    [Inhibitory reversal potential], [$E_I$], [-80], [-80], [mV],
    [Spike threshold], [$V_(upright(t h))$], [-50], [-50], [mV],
    [Reset voltage], [$V_(upright(r e s e t))$], [-65], [-65], [mV],
    [Refractory period], [$tau_(upright(r e f))$], [1.2 / 0.60], [3.0 / 1.5], [ms],
    table.cell(colspan: 5)[Synaptic decay],
    table.hline(),
    [Excitatory decay], [$tau_E$], [2.0], [2.0 input / E→E; 1.0 E→I; 0.75 sender→C], [ms],
    [Inhibitory decay], [$tau_I$], [6.0], [9.0 I→E; 6.0 I→I], [ms],
  )]
  , kind: table
  )

]
], [
#strong[Table 1.] Values describe the reference classifier used for the inhibitory-pool comparison and the fixed spatial relay. Paired neuron values are E / I; a single value applies to both. Relay neuron values apply to each of A, B and C. Membrane settings and synaptic decays come from the selected native snapshots; the synaptic reversal potentials are fixed constants of their recorded COBA-LIF model versions. Relay excitation includes sensory and cue input. Weight distributions and population sizes vary between experiments.
])
These dynamics define how a chosen network responds to its inputs. Suitable coupling, drive and cellular properties can support PING's excitation--inhibition--recovery sequence. "Loop-off" specifies only the wiring; asynchronous irregular activity must be demonstrated from recordings. With the circuit defined, the next step is to train the classifier's input and readout pathways for a task.

​<methods-training>

== 3.3 Training
<33-training>
The dynamics above determine how activity evolves; training determines which input representations and readout mappings are learned. The reported classifiers used MNIST handwritten digits 0--9, training input→E and E→readout weights while keeping E→I and I→E feedback fixed. This tests whether useful representations can be learned under the feedback dynamics without prescribing a temporal code. Isolated presentations reset neuronal and output states; continuous streams retained hidden voltages and synaptic states between images.

=== 3.3.1 Encoding and task objective
<331-encoding-and-task-objective>
Training begins by converting images into spikes that can drive the circuit. Each 28×28 image supplies 784 random spike channels, one per pixel. Intensities divided by 255 give brightness between zero and one; brighter pixels spike more often. Each timestep draws

​<training-encoding>

#block[
#block[
$ s_j\[k\]tilde.op "Bernoulli"\(p_j\)\,#h(2em) p_j = a_j r_(upright(i n p u t\,m a x)) Delta t_(upright(s i m)) . $
]
]
Here, $j$ indexes pixels, $k$ updates, $s_j\[k\]in { 0\,1 }$ spike occurrence and $a_j in\[0\,1\]$ normalised intensity. Bernoulli probability $p_j$ gives a spike, otherwise none. Brightest-pixel rate $r_(upright(i n p u t\,m a x))$ is in Hz; in #link(<training-encoding>)[Equation 4], $Delta t_(upright(s i m))$ is in seconds, making $p_j$ dimensionless and restricted to \[0,1\]. Draws are independent across pixels, timesteps and training presentations.

The resulting hidden activity must then be converted into a digit prediction. Ten spiking output units, one per digit, receive weighted current-step hidden E spikes as current-like increments to dimensionless states. States decay with a 2-ms time constant; reaching threshold one emits a spike and subtracts one. Units have no refractory period and emit at most once per update. Ordinary classification scores average states before subtraction. Cross-entropy favours the correct digit's score relative to others, averaged across a minibatch:

​<training-objective>

#block[
#block[
$ z_(b\,c) & = 1 / N_t sum_(k = 1)^(N_t) tilde(u)_(b\,c)\[k\]\,\
L_(upright(C E)) & = - 1 / B sum_(b = 1)^B log #h(-0.167em) (frac(exp\(z_(b\,y_b)\), sum_(c = 0)^9 exp\(z_(b\,c)\))) . $
]
]
Here, $b$ indexes images in batch size $B$, $c in { 0\,dots.h\,9 }$ digit classes, and $N_t$ presentation steps. Dimensionless $tilde(u)_(b\,c)\[k\]$ is pre-subtraction state, $z_(b\,c)$ its average and $y_b$ the correct digit. Largest score wins; the logarithm's fraction normalises scores, giving dimensionless mean loss $L_(upright(C E))$. Continuous-stream evaluations instead use accumulated output-spike counts. Output states and score accumulators start at zero and clear at supplied image boundaries; accumulators do not decay within presentations.

To examine the accuracy--activity trade-off, some classifiers supplement the classification loss with a firing cost when E activity exceeds a reference rate:

​<training-rate-penalty>

#block[
#block[
$ L_(upright(t o t a l)) = L_(upright(C E)) + lambda_(upright(r a t e)) / B sum_(b = 1)^B [frac(max\(0\,r_(E\,b) - r_(E\,upright(c e i l))\), 1 thin upright(H z))]^2 . $
]
]
Here, $r_(E\,b)$ is image $b$'s E spike count divided by population size and duration (seconds); reference $r_(E\,upright(c e i l))$ is also in Hz. Division by $1 thin upright(H z)$ makes excess dimensionless. The coefficient $lambda_(upright(r a t e))$ sets penalty strength; $lambda_(upright(r a t e)) = 0$ gives unpenalised training. Per-image penalties are averaged across the batch; they encourage lower firing without a hard cap.

=== 3.3.2 Optimisation and checkpoint selection
<332-optimisation-and-checkpoint-selection>
The chosen loss supplies the gradients that AdamW uses to adjust weights over 50 epochs (training-set passes), with learning rate 0.0004, minibatch size 256 and zero weight decay (weight shrinkage). Before updates, gradient vectors with Euclidean length above one were rescaled to one; afterwards, negative trainable weights were clamped to zero. This gradient clipping is distinct from #link(<training-damping>)[voltage-gradient damping], described below.

Checkpoint selection chose the saved model with lowest held-out validation cross-entropy, averaging three random spike encodings per image and excluding the activity penalty. Fixed encoding seeds ensured identical validation draws across epochs. Validation images did not update weights; a separate test set influenced neither training nor selection. Results distinguish final-epoch and best-validation checkpoints.

=== 3.3.3 Surrogate derivatives and gradient damping
<333-surrogate-derivatives-and-gradient-damping>
The weight updates above require gradients through the sequence of simulated states. Two numerical choices determine how these gradients are calculated: a surrogate derivative supplies a learning signal at spike thresholds, and gradient damping controls derivatives through hidden-voltage increments. Both modify the backward calculation while retaining the forward simulation. Their definitions below keep the learning procedure distinct from the circuit dynamics under study.

Backpropagation through time traces prediction error through every presentation step, computing loss sensitivity to weights. Binary thresholds lack useful ordinary derivatives, so backward calculations substitute a smooth near-threshold surrogate. The fast-sigmoid derivative follows Neftci and colleagues' (2019) review \[#link(<ref-35>)[35]\]:

​<training-surrogate>

#block[
#block[
$ frac(partial s, partial xi) approx psi\(xi\)= frac(beta, \(1 + beta\|xi\|\)^2) . $
]
]
Here, $s$ indicates a spike, $xi$ is distance from threshold and $psi$ the surrogate derivative supplying a near-threshold training signal. Hidden distances use mV, output distances normalised state units, and $beta = 1$ in these conventions. Forward spikes remain binary.

The surrogate supplies a derivative at the spike threshold. Across many timesteps, gradients can be amplified by interactions between voltage, conductance and recurrent spike pathways. We damp derivatives through hidden E and I voltage increments to reduce this amplification during backpropagation, limiting the risk of exploding gradients inside the calculation. Gradient clipping acts later on the completed parameter gradient. #link(<training-damped-jacobian>)[Equation 9] describes only the direct dependence on previous voltage with conductances held fixed, not these additional paths. Damping preserves the forward voltages and spikes and is implemented using a stop-gradient operator:

​<training-damping>

#block[
#block[
$ cal(D)_(alpha_(upright(g r a d)))\(x\) & = alpha_(upright(g r a d)) x +\(1 - alpha_(upright(g r a d))\)"sg"\(x\)\,\
alpha_(upright(g r a d)) & = 1 / d_(upright(g r a d))\,#h(2em) d_(upright(g r a d)) = 1000\,\
macron(V)\[k + 1\] & = V\[k\]+ cal(D)_(alpha_(upright(g r a d)))\(F\[k\]\). $
]
]
The operator $"sg"\(x\)$ returns $x$ with zero backward derivative. Dimensionless divisor $d_(upright(g r a d))$ gives $alpha_(upright(g r a d)) = 10^(- 3)$. Its argument $x = F\[k\]$ is the exponential-Euler increment from #link(<circuit-membrane>)[Equation 1], with updated conductances fixed and before voltage clipping. $macron(V)\[k + 1\]$ precedes clipping, reset and refractory handling; $x$, $F\[k\]$, $V\[k\]$ and $macron(V)\[k + 1\]$ are in mV. Damping scales derivatives through $F\[k\]$, including conductance and prior-voltage dependence; carried-over $V\[k\]$ retains derivative one.

Applying this operator to the membrane increment determines how voltage sensitivity passes between timesteps during training. With updated conductances fixed, the backward derivative with respect to the previous voltage is

​<training-damped-jacobian>

#block[
#block[
$ (frac(partial macron(V)\[k + 1\], partial V\[k\]))_(upright(B P)) = 1 - alpha_(upright(g r a d)) [1 - exp #h(-0.167em) (- frac(Delta t_(upright(s i m)) g_(upright(t o t))\[k + 1\], C_m))] . $
]
]
Here, $upright(B P)$ denotes backpropagation and $g_(upright(t o t))\[k + 1\]= g_L + g_E\[k + 1\]+ g_I\[k + 1\]$ total conductance (µS). With $Delta t_(upright(s i m))$ in ms and $C_m$ in nF, the exponent is dimensionless.

Both hidden populations receive identical damping in both architectures. Conductance, surrogate-spike and output-state updates have no separate damping. Hidden reset, refractory holds and clipping block affected retained-voltage derivatives, while surrogate derivatives remain through spike output. Output subtractive resets retain derivatives through spikes. The software framework below implements these derivative rules together with the forward circuit updates.

== 3.4 Toolbox and implementation
<34-toolbox-and-implementation>
These circuit and training definitions are implemented in #link("https://github.com/eoinmurray/snnlab")[SNNLab], using Python and PyTorch. Tensor operations update neurons together on graphics processing units (GPUs), and automatic differentiation computes training derivatives. Network definitions specify populations, connections, dynamics and delays separately from input, recording and training settings. A common implementation allows the same circuit to be trained, measured and perturbed, linking task performance to its underlying activity.

To relate task performance to the simulated dynamics, the same runs record spikes, voltages and conductances alongside rates, rhythms and output measures. These recordings allow performance changes to be examined together with changes in inhibition, responsiveness and timing.

Numerical checks support the link between those recordings and the intended equations. The #link("https://github.com/eoinmurray/snnlab/tree/main/tests/sim")[simulator test suite] checks voltage and conductance updates, spikes, refractory periods, derivatives and saved-training-state restoration against analytical solutions, stored outputs and independent simulators: #link("https://github.com/eoinmurray/snnlab/blob/main/tests/sim/test_brian2_conformance.py")[Brian2 for conductance-based dynamics] and #link("https://github.com/eoinmurray/snnlab/blob/main/tests/sim/test_snntorch_conformance.py")[snnTorch for current-based dynamics]. Current-based inputs prescribe currents rather than voltage-dependent conductances. Comparisons must match equations, parameters and update order to avoid different spike times.

Alongside these numerical checks, saved networks, weights and recordings allow each reported result to be inspected. Reproduction also needs software version, numerical settings, training configuration, checkpoint-selection rule, evaluation procedure and random seeds, which fix draw sequences. Together these identify each result's implementation and protocol, providing the basis for the classification and selective-communication comparisons in Sections 4 and 5.

= 4. Completed Work
<4-completed-work>
The completed work examines how reciprocal excitatory--inhibitory feedback affects digit recognition, spiking activity and robustness to changing input conditions. The studies progress from untrained feedback responses to trained classifiers, a reduced inhibitory pool and continuous image streams. They establish the representations and activity--performance comparisons used by the ongoing communication programme in Section 5.

== 4.1 Efficiency and robustness
<41-efficiency-and-robustness>
The CTC account in Section 2.3 motivates the hypothesis that greater spike influence could preserve information with less activity. Testing this requires performance and firing-rate measurements across input strengths and durations. Excitatory spike savings alone do not establish energy savings, which also depend on inhibition and synaptic costs.

The completed experiments progress from untrained feedback responses to trained accuracy--activity comparisons, inhibitory-pool reduction and continuous image streams. This sequence tests whether lower activity supports useful computation and how performance depends on the circuit and input conditions.

Untrained networks (#link(<methods-circuits>)[Section 3.2]) were compared with reciprocal E--I coupling enabled or disabled. Loop-off produced dispersed E spikes and silent I cells; loop-on produced recurring E and I volleys with a spectral peak near 55.9 Hz (#link(<efficiency-circuit>)[Figure 2]C--E,G). Rasters show spikes over time, one row per neuron. Their illustrative input rates differ, preventing matched-input firing-rate comparisons.

Matched input sweeps raised loop-off E firing from 1.7 to 484.6 Hz; loop-on stayed between 1.7 and 11.6 Hz (#link(<efficiency-circuit>)[Figure 2]F,H). Stronger input could therefore recruit inhibition while keeping E firing low.

#report-figure("efficiency-circuit", "assets/figure-02-overview_compound.svg", [
#strong[Figure 2. Reciprocal feedback produces rhythmic population activity with low excitatory rates.] The rasters show spike timing; the rate sweeps show responses over the same input range. #strong[\(A--B)] Loop-off and loop-on architectures: X denotes input channels, E excitatory neurons and I inhibitory neurons. Diagram weight subscripts identify target then source; arrowheads indicate excitation and bars inhibition. #strong[\(C--D)] 400-ms illustrative responses of 1024 E and 256 I neurons to 1024 Poisson channels (random spike inputs with a specified average rate), at 5 Hz per channel for loop-off and 45 Hz for loop-on. E spikes are black and I spikes red. #strong[\(E,G)] E-population power spectral density (power across frequencies), after subtracting the mean activity in arbitrary units; the dashed line marks the interpolated loop-on peak. #strong[\(F,H)] Mean per-neuron E/I rates over matched 2--100-Hz input sweeps, using the same networks and fixed weights. Each condition comprises one seed-42 trial, without uncertainty estimates. F and H use different vertical scales.

])
To test how this suppression depends on feedback strength, we varied the means of the E→I and I→E weight distributions independently (#link(<circuit-weights>)[Equation 3]). Eleven settings in each direction gave 121 combinations, with the external input rate held fixed. Setting either feedback strength to zero left E cells firing near 169 Hz. Many combinations with both pathways active produced lower firing rates and more strongly grouped activity (#link(<efficiency-coupling>)[Figure 3]A,C). At the strongest pair tested, mean E firing was 3.8 Hz. The raster examples show dense activity becoming separated groups of spikes, called volleys.

We measured this grouping using an autocorrelation, which compares the E-population activity trace with time-shifted copies of itself. In the smoothed curve, the temporal-structure score compares a peak at positive delay with the first trough that follows it. The score is the peak height minus the trough height, divided by their sum. This dimensionless score is called lobe--trough contrast: equal heights give zero, and a positive peak with a zero trough gives one. It measures grouping and suppression over short time delays. Establishing a repeating oscillation and its frequency requires the rasters or spectra as additional evidence.

#report-figure("efficiency-coupling", "assets/figure-03-turnon_maps_compound.svg", [
#strong[Figure 3. Reciprocal coupling controls firing rates and temporal structure.] #strong[\(A--C)] Mean per-neuron E rate, I rate and autocorrelation lobe--trough contrast (a score of short-lag temporal structure) across the 11×11 grid. The horizontal label $W_(I\,E)$ denotes the E→I mean of the normal distribution used to draw weights and the vertical label $W_(E\,I)$ the I→E parent mean, following the target-then-source convention. Means are in µS before setting negative draws to zero and dividing by the sending-population size. Each E neuron received a private 100-Hz Poisson channel. Measurements use 900 ms after discarding an initial settling period of 100 ms; B's grayscale is clipped at the 92nd percentile. #strong[\(D--F)] Illustrative 200-ms rasters at pairs of distribution means (0, 0), (0.6, 1.2) and (3, 6) µS, respectively, showing 160 E neurons in black and 48 I neurons in red. Each grid condition uses one untrained network and seed, without uncertainty estimates.

])
Both MNIST architectures learned input and readout weights with fixed feedback (#link(<methods-training>)[Section 3.3]). Full-MNIST reference classifiers reached mean final validation accuracies of 95.3% loop-off and 91.4% loop-on (#link(<efficiency-classification>)[Figure 4]A--C), showing useful information survived the lower activity.

#link(<efficiency-classification>)[Figure 4]D compares training with and without the #link(<training-rate-penalty>)[Equation 6] penalty. Unpenalised loop-on achieved 89.8% test accuracy at 16.6 Hz mean E firing, versus 90.9% at 88.2 Hz loop-off: a 5.3-fold reduction costing 1.1 percentage points. Stronger penalties reduced rates and accuracy. At the 10-Hz training reference, measured rates were similar (9.08 versus 8.97 Hz), but loop-on accuracy was higher (88.6% versus 83.5%). References were training targets, not caps.

#report-figure("efficiency-classification", "assets/figure-04-results_compound.svg", [
#strong[Figure 4. Classification accuracy and excitatory activity with fixed reciprocal coupling.] #strong[\(A--B)] Illustrative 200-ms responses to digit-0 sample 0 from final unpenalised full-MNIST checkpoints, seed 42; E spikes are black and I spikes red. #strong[\(C)] Validation learning curves, averaged across three independently trained networks per architecture without uncertainty intervals. A--C use 54,000 optimisation and 6,000 validation images. #strong[\(D)] Separate classifiers trained on 6,300 optimisation and 700 validation images, evaluated at their final checkpoints on the same 1,000 held-out test images. Points and bars on both axes show means ± standard error of the mean across three independent training repeats. The standard error estimates uncertainty in the mean; it is not the full spread of individual results. Loop-off is shown by red squares and loop-on by black diamonds. Numerical labels denote training ceilings of 1, 2.5, 5, 10 and 25 Hz; stars indicate unpenalised training. The loop-on 25-Hz point nearly coincides with its unpenalised star.

])
This supports a better trade-off between accuracy and excitatory activity under the tested conditions; energy costs also include inhibition and synaptic processing. To examine the supporting inhibitory cost, a trained classifier's I pool was reduced while fixing its 1024-cell E pool and input and readout weights. Retained I→E weights were multiplied by the original-to-retained pool-size ratio to compensate nominal inhibition (#link(<efficiency-inhibitory-pool>)[Figure 5]C). Reducing I cells from 256 to 1 retained 88.9% test accuracy versus 89.9% originally (B). Aggregate E+I spike rate fell 60.3% in a matched digit-zero probe (A). Thus a smaller pool retained substantial accuracy with fewer total spikes; rates concern one image, and one checkpoint was tested without retraining.

#report-figure("efficiency-inhibitory-pool", "assets/figure-05-firing-rates.svg", [
#strong[Figure 5. Smaller inhibitory pools reduce total spiking while retaining digit classification.] #strong[\(A)] Population-wide E (black), I (red) and total E+I (cyan) spike rates from the same digit-zero input at each I-pool size, over a 200-ms presentation from fresh state. Rates sum across neurons and exclude readout spikes. These are single-image measurements, separate from the accuracy trials. #strong[\(B)] Accuracy on the same 1000 official MNIST test images, sampled uniformly without replacement using seed 42, without class stratification. One matched Poisson draw per image uses encoder seed 20260415. Classification selects the largest trial-mean pre-reset readout voltage. #strong[\(C)] Per-connection strength multipliers relative to the original network: E→I (black) remains unchanged; I→E (red) scales by original I-pool size divided by retained size. This compensates nominal summed inhibition without guaranteeing identical conductances or dynamics. All panels use log₂ pool-size axes, and C also uses a log₂ multiplier axis. The E pool and trained input/readout weights are fixed. One trained checkpoint and one nested inhibitory-subset realisation are shown, without retraining or across-seed uncertainty estimates.

])
The next test asked whether useful classification persists when previous inputs leave neuronal state behind. Three classifiers trained on isolated images at 0.5--25 Hz processed five-image streams using accumulated output spikes (#link(<methods-training>)[Section 3.3]). Hidden voltages and conductances persisted; output states and counts reset at supplied image boundaries. A separately selected example classified all five digits despite varying duration and input strength (#link(<efficiency-streaming>)[Figure 6]A--D). As the first candidate meeting a predefined five-correct criterion, it demonstrates capability, not typical reliability.

All networks and duration--rate conditions reused 40 ordered five-image streams with separate encoding draws. At 25-Hz maximum-pixel input, increasing duration from 25 to 200 ms raised mean accuracy from 75.2% to 90.3%. At 200 ms, raising input from 0.5 to 5 Hz increased accuracy from 26.3% to 82.7% (#link(<efficiency-streaming>)[Figure 6]E--F). Both input strength and accumulation time mattered. These evaluations map the operating range of one loop-on classifier family; a comparative robustness advantage over loop-off was not tested here.

#report-figure("efficiency-streaming", "assets/figure-06-continuous_stream_compound.png", [
#strong[Figure 6. Spike-count classification with continuing hidden state.] Three validation-selected classifiers were evaluated with frozen weights. #strong[\(A--C)] Selected seed-42 example: digits 1, 7, 9, 5 and 2 at duration--rate pairs (100 ms, 5 Hz), (200 ms, 7.5 Hz), (50 ms, 25 Hz), (100 ms, 15 Hz) and (200 ms, 10 Hz). A shows images and labels; B/C show the first 200 E/64 I neurons in black/red. Dotted lines mark supplied image boundaries. #strong[\(D)] Cumulative output-spike counts converted into relative shares by the softmax transformation, with the true class red and others grey. These shares are not calibrated probabilities, and the dashed 0.5 line is not a decision threshold; the largest final count determines classification. #strong[\(E)] Mean percentage accuracy over four durations and eleven rates, without uncertainty intervals. Each network and condition used the same 40 ordered five-image streams, giving 200 decisions, with separate encoding draws. Duration and rate were constant within each quantitative stream. #strong[\(F)] The same 200-ms evaluations, showing mean ± standard error of the mean across the three networks on a logarithmic input-rate axis. The illustrative stream was selected separately from this image bank.

])
== 4.2 What the completed work establishes
<42-what-the-completed-work-establishes>
Reciprocal E--I feedback limited excitatory activity and organised volleys across tested inputs. Trained classifiers retained substantial accuracy, with activity-constrained comparisons showing conditions favouring loop-on accuracy--rate trade-offs (#link(<efficiency-circuit>)[Figures 2--4]). The inhibitory-pool reduction also identified one configuration retaining accuracy with fewer total E+I spikes in the single-image probe (#link(<efficiency-inhibitory-pool>)[Figure 5]). Together these establish that the feedback dynamics are compatible with useful learned representations at lower activity under the tested conditions.

Classifiers processed successive digits with continuing hidden voltages and conductances; accuracy depended on input strength and duration (#link(<efficiency-streaming>)[Figure 6]). Supplied image boundaries mean autonomous input-boundary recognition remains unestablished.

These classification studies provide trained representations and a framework for comparing task accuracy with activity under inhibitory feedback. They establish useful operation in the tested circuits, while leaving open how much relative spike timing contributes to performance. Excitatory spike savings alone do not establish energy savings.

== 4.3 Biological implications and limits
<43-biological-implications-and-limits>
Inhibitory feedback could regulate activity quantity and timing. Sohal and colleagues' (2009) pyramidal-triggered parvalbumin inhibition provides a physiological basis for gamma generation \[#link(<ref-7>)[7]\]; these controlled simulations test computational consequences. Physiological and behavioural experiments must establish whether biological circuits use them for these tasks.

Single-voltage cells omit dendritic electrical structure; broad E and I classes omit interneuron diversity, including stimulus-dependent somatostatin contributions \[#link(<ref-10>)[10]\]. Chosen or trained weights identify workable connections without explaining their developmental or plastic acquisition.

Population spike rhythms differ from LFP gamma. Extracellular voltage depends on transmembrane currents, geometry and source and electrode positions \[#link(<ref-41>)[41]\]. Direct recording comparisons need a model mapping simulated activity to measured signals.

Biological signalling costs include action potentials and synaptic processing \[#link(<ref-42>)[42]\]. Interpreting efficiency requires weighing excitatory savings against supporting inhibitory spikes and synaptic interactions alongside performance.

The completed classifiers provide a starting point for the ongoing work in Section 5: combining learned representations with a circuit that selects between simultaneous inputs. That programme asks how the selected information reaches a receiver and whether relative spike timing contributes beyond accompanying rate and inhibitory changes.

= 5. Ongoing Work
<5-ongoing-work>
The ongoing selective-communication programme connects the trained representations from Section 4 with a relay circuit for choosing between simultaneous inputs. It begins with a fixed spatial-pattern relay, for which results are already available, and extends the same approach to learned digit representations. This section brings these stages together while distinguishing the recorded fixed-relay evidence from work on the learned relay and its planned evaluations.

== 5.1 Selective communication between fixed spatial patterns
<51-selective-communication-between-fixed-spatial-patterns>
Classification tests whether a circuit preserves enough information to identify an input. Selective communication adds a different demand: choosing between inputs that are present simultaneously. Building on the CTC account in Section 2.3, the fixed-relay study measures which input is represented in the receiver and how sender spikes support it. This tests communication in terms of the information reaching a receiver.

Börgers and Kopell (2008) \[#link(<ref-15>)[15]\] simulated competing inputs to an E--I target. Coherent gamma input could entrain it---make it follow the input rhythm---despite a distractor's greater mean excitation. Removing inhibition weakened selection, extending competition between cells to competition between sources.

Akam and Kullmann (2012) \[#link(<ref-18>)[18]\] tested signal recovery from competing population codes (stimulus-specific activity patterns across neurons). Periodically varying receiver responsiveness, or gain, selected the target, but distractors entering its frequency band increased decoding error. Signal recovery supplied the functional test beyond coherence.

A fixed spatial-pattern relay isolates competition between known representations before introducing task learning. All weights are fixed. Its measurements distinguish represented content, sender-spike contributions, correctness, stability and onset. Senders A and B project to C (#link(<attention-circuit>)[Figure 7]); each has local E--I feedback. Gaussian (bell-shaped) A and B input profiles occupy different positions on a circular map with neighbouring endpoints. Fixed sensory and inter-area connections favour nearby positions; A→C and B→C matrices are identical. A uniform cue adds 3 Hz to every attended input channel without specifying spatial firing. A contrast cue raises profile height and lowers baseline, preserving expected spatial-mean input. Both patterns remain while either cue switches from A to B.

#report-figure("attention-circuit", "assets/figure-07-circuit.svg", [
#strong[Figure 7. Circuit for selecting between simultaneous spatial inputs.] Each area contains 400 E and 100 I neurons; each external stream has 1024 channels. X denotes sensory input to A/B and uniform background input to C; U denotes the cue. The cue goes to A before the switch and B afterwards. E populations are black and I populations red. Weight subscripts identify target then source; grey sender-E→C-I paths have zero weights. All weights are fixed, with no task learning.

])
A decoder partitions recordings into complete population cycles at activity troughs, then fits each cycle's C firing as a non-negative mixture of uniform background and fixed Gaussian A and B templates using nonnegative least squares. The larger A or B contribution determines dominance; ties or total amplitude below 1 Hz are unresolved. Three measures distinguish correctness, switching and onset.

Success in cue period $e$ is the fraction of retained cycles dominated by the attended pattern:

​<attention-success>

#block[
#block[
$ S_e = N_(upright(c o r r e c t)\,e) / N_e . $
]
]
Here, $e$ denotes attend A or attend B, $N_e$ counts complete C cycles in its settled window (after allowing cue responses to develop), and $N_(upright(c o r r e c t)\,e)$ counts attended-pattern dominance. Counts and $S_e$ are dimensionless; one means all correct. Unresolved cycles fail; no retained cycles means unavailable. Combined success equally averages period scores.

Flickering is the frequency of dominance changes between consecutive resolved cycles within a cue period:

​<attention-flicker>

#block[
#block[
$ F_e = N_(upright(c h a n g e s)\,e) / N_(upright(p a i r s)\,e) . $
]
]
Here, $N_(upright(p a i r s)\,e)$ counts adjacent resolved pairs and $N_(upright(c h a n g e s)\,e)$ their dominance changes. Unresolved cycles break pairs; pairs never cross cue boundaries. Dimensionless $F_e$ ranges from zero (no changes) to one (every pair changes), and is unavailable without pairs. Pooled scores divide total changes by total pairs. A consistently wrong representation can have low success and flickering.

Selection latency identifies the first cycle of three consecutive attended-dominant cycles after cue onset:

​<attention-latency>

#block[
#block[
$ L_e = min #h(-0.167em) {k in { 1 \, dots.h \, M_e - 2 } : z_(e\,k) = z_(e\,k + 1) = z_(e\,k + 2) = a_e} . $
]
]
Here, $M_e$ counts complete C cycles entirely within the cue period, $k$ indexes them from one, $z_(e\,k)$ is the dominance label and $a_e in { A\,B }$ the attended label. Unlike settled scores, latency includes initial responses but excludes onset-crossing cycles; unresolved cycles interrupt runs. The cycle index $L_e$ equals one for onset in the first eligible cycle, not zero elapsed time. Without a qualifying run, latency is unobserved. Early selection need not persist.

Uniform cueing shifted C's representation with intermittent competitor excursions (#link(<attention-uniform>)[Figure 8]). In the displayed seed-186 trial, success was 0.72 during attend A and 0.55 during attend B; flickering was 0.24 and 0.23, respectively. Onset latencies were 1 and 1 cycles, separating onset from persistence.

#report-figure("attention-uniform", "assets/figure-08-rasters.svg", [
#strong[Figure 8. Uniform cueing biases the receiver's spatial response.] #strong[\(A--C)] Sender A, sender B and receiver C rasters: E spikes black, I spikes red. The cue switches at 1200 ms; dotted lines delimit settled windows of 250--1100 ms and 1450--2300 ms. Each sender receives a Gaussian sensory profile with baseline 22 and spatial mean (average across input positions) 26 Hz/channel. The uniform cue contributes 3 Hz/channel to A before the switch and B afterwards. C receives independent uniform background at 28 Hz/channel and no cue. Inhibitory populations have no direct external drive. This trial was selected after inspecting input seeds 185--189 for smoother detected relative phase, rather than higher selection scores; it is one illustration, not a seed average. Figure 9 uses the same recording.

])
#link(<attention-phase>)[Figure 9] relates representation to timing. Phase increases from one population peak to the next; for the wrapped sender-minus-C difference, positive values mean the sender leads C within the cycle and negative values mean it lags. Wrapped phase gives within-cycle differences; unwrapped phase retains whole-cycle gains and losses. Dominance clusters at preferred wrapped phases. Local locking $E\(t\)$ averages phase differences as directions around a circle, taking the mean-vector length over the latest 5 receiver peaks ($t$ in ms) \[#link(<ref-37>)[37]\]. Values near one indicate consistent timing, but identify neither the represented pattern nor exact whole-cycle shifts.

The grey band measures whether natural sender volleys support C's representation. Continuations from the same saved state, with and without each volley's arrivals, measured losses over one and two complete C cycles at unchanged baseline boundaries. Losses covered sender-pattern amplitude and advantage over the competitor. Taking the smallest loss across both measures and durations, with two-cycle losses normalised per cycle, tests persistent support rather than transient timing displacement.

#report-figure("attention-phase", "assets/figure-09-relative-phase.svg", [
#strong[Figure 9. Spatial dominance and sender--receiver phase.] This uses the same seed-186 trial as Figure 8. #strong[\(A)] Unwrapped sender-minus-C phase in cycles. #strong[\(B)] Phase wrapped to ±0.5 cycles; traces break at the wrap. #strong[\(C)] Local phase locking over the latest 5 C-peak samples; incomplete windows are unavailable. A is black and B red. Lines sample each C excitatory peak; dots identify the spatial pattern dominant in C. Phase is estimated by interpolation between detected population peaks, without correcting for the delay before a spike reaches its target. The cue switches at 1200 ms. The grey band in B uses 150 observed packets across 75 receiver states: selected bins contain at least 3 packets and have median persistent deletion effects at least half the positive supported peak, at a resolution of 1/16 cycle. The circuit's delays are retained during spike removal, and the unmodified replay reproduces the original spikes. Sparse phases remain unmeasured; weaker effects outside the band are possible.

])
Contrast cues raise attended Gaussian height above baseline while lowering baseline to preserve 26 Hz/channel spatial-mean input (#link(<attention-contrast-profiles>)[Figure 10]). Contrast ratio divides attended by unattended profile height. Widths, weights and unattended profile remain fixed; uniform cueing is off. This redistributes input without increasing its expected mean.

#report-figure("attention-contrast-profiles", "assets/figure-10-contrast-examples.svg", [
#strong[Figure 10. Sensory contrast cues with matched expected mean rates.] Before the switch, A is attended (red solid) and B unattended (blue dashed). #strong[\(A--B)] Attended Gaussian modulation is multiplied by 1.25 and 3, respectively, while its uniform baseline compensates to preserve the shared spatial mean of 26 Hz/channel (dotted line). Spatial position is dimensionless on the unit circle. At 1200 ms, B receives the higher contrast and A returns to the unattended profile. The separate uniform cue is off. Equal expected external means do not guarantee equal realised spike counts or sender firing rates.

])
At 3× contrast, a selected trial shifted preference while retaining both patterns and brief competitor dominance (#link(<attention-contrast-example>)[Figure 11]). Success was 0.82 during attend A and 0.74 during attend B. Selection placed both scores near 0.8, illustrating partial selection rather than independently estimating mean performance.

#report-figure("attention-contrast-example", "assets/figure-11-contrast-rasters.svg", [
#strong[Figure 11. Partial selection under a mean-matched contrast cue.] #strong[\(A--C)] A/B/C rasters: E black, I red. Seed 188, attended Gaussian modulation 3×, uniform cue 0 Hz/channel and C background 32 Hz/channel. A has higher contrast before 1200 ms and B afterwards. Dotted lines mark the same settled windows as Figure 8. The trial was selected after inspecting the saved results to minimise the larger absolute distance of its two period-success scores from 0.8, across saved contrast trials. Its pooled retained-cycle success is 0.78; this pooled value differs in definition from the equally weighted period average described above. No seed averaging is applied to this raster.

])
Across 5 input seeds (#link(<attention-contrast-sweep>)[Figure 12]), small contrast increases did not consistently help. At 3×, mean success was 0.78 during attend A and 0.83 during attend B. At 6×, these rose to 0.99 and 0.98; flickering fell to 0.02 and 0.03, respectively. Mean latencies were 1.6 and 1 cycles. C rates also changed: matched expected external means did not fix receiver activity.

#report-figure("attention-contrast-sweep", "assets/figure-12-contrast-sweep.svg", [
#strong[Figure 12. Selection improves at stronger sensory contrasts in the tested circuit.] #strong[\(A--B)] Attend-A and attend-B periods. Success S is solid with circles and flickering F dashed with triangles on the left axis; latency L is dotted with squares on the green right axis, in cycles. Attend A is red and attend B blue. #strong[\(C--D)] Mean per-neuron C excitatory rates (solid circles) and inhibitory rates (dashed triangles), in Hz. Lines show means and shading/bars ±1 sample standard deviation across input seeds 185, 186, 187, 188, 189. Latency summaries include observed values only; count labels flag missing observations. Ratio one has no contrast cue, so A/B are nominal periods. The uniform cue is off and C background is 32 Hz/channel. Both sensory inputs retain equal expected spatial means. These seeds change the random input spikes while keeping the circuit fixed. They include seeds previously used in tuning, so they do not provide an independent test across new inputs and circuit initialisations.

])
These results demonstrate selective transmission in a rhythmic network, but do not establish a causal role for the rhythm itself. Selectivity could depend on firing rates, inhibitory conductances or responsiveness, with rhythmic activity accompanying it. Deleting natural sender volleys identifies inputs that support the receiver's representation, but does not isolate whether their rhythmic timing causes selection. Ongoing work in Section 5.2 will aim to isolate timing's causal contribution through count-preserving timing interventions while measuring the associated rate and inhibitory changes.

== 5.2 Learned selective communication
<52-learned-selective-communication>
Building on the fixed-relay results in Section 5.1, this ongoing study asks whether a cue can select which of two simultaneous digit images influences a shared receiver across unfamiliar images and independent trained networks.

#proposal-card([
#strong[Ongoing study: Learned selective communication]

#strong[Hypothesis:] Alignment with the receiver's gamma cycle gives the cued input greater influence than its competitor, beyond differences in spike counts.

], [
+ #block(sticky: true, breakable: false)[#strong[Design and comparisons]
  ]
  Ongoing work combines the learned digit representations with cue-selected transmission between competing images that remain simultaneously present. Reconstruction measures retained pixel structure; classification measures digit identity. This moves from selection between fixed spatial profiles to selection between task-trained representations across unfamiliar images. Results are not reported here.

  The initial plan would train sensory→E and C→readout connections by surrogate-gradient learning on isolated inputs presented through either sender, while keeping local E--I feedback, inter-area pathways and cue projections fixed. Classification and reconstruction would initially use separate networks and task-specific readouts. Frozen-weight evaluation on simultaneous pairs would then test whether the relay transfers recognition to cue-dependent selection. If isolated recognition succeeds but selection fails, a separately identified follow-up would train on cue-selected competing pairs, testing what additional learning under competition supplies.

  The proposed evaluation would compare isolated-input performance through either sender pathway with competing digit pairs in the A/B→C relay, switching which sender the cue favours. Weights would remain frozen across cue directions, held-out images and independent training repeats. Isolated-input and uncued competing-input conditions would distinguish failures of recognition from failures of selection.

+ #block(sticky: true, breakable: false)[#strong[Measurements and interpretation]
  ]
  Classification of the cued digit and pixel reconstruction would measure selected identity and retained structure. Correctness, switching latency and competitor excursions would be measured alongside E+I activity. Count-preserving sender replay would compare independent shifts that alter relative alignment with common shifts that preserve it. Performance changes would test receiver use of timing while tracking rates and inhibitory conductances; residual differences would limit gamma-specific attribution.

+ #block(sticky: true, breakable: false)[#strong[Relevance]
  ]
  This extends CTC's transmission claim to learned representations and generalisation. The planned evaluations would test whether timing supports useful input selection and establish a trained, frozen circuit for the rivalry proposal in Section 6.1.

])
== 5.3 Status and next steps
<53-status-and-next-steps>
The completed fixed-relay measurements show that uniform cueing and matched-mean sensory contrast can bias selection between competing inputs. Success, flickering and latency separate correctness, switching and onset, while volley deletion measures sender contributions (#link(<attention-circuit>)[Figures 7--12]). Selection remains imperfect, and deleting natural volleys does not by itself isolate the causal role of relative timing.

The immediate aim is to establish recognition and cue-directed selection in the learned relay, then test the receiver's dependence on relative timing. Section 6 develops proposals for persistent competition, feature associations and contextual guidance, followed by briefer prospects for memory and plasticity.

= 6. Prospective Experiments
<6-prospective-experiments>
The prospective experiments extend the ongoing selective-communication work in Section 5. Rivalry first asks whether the trained circuit sustains and switches between competing representations without cue changes. Binding and prediction then test feature associations and contextual expectations. Memory and plasticity are longer-term prospects for temporal organisation and learning, to be developed as the core work progresses. Learned selective communication remains the core programme; these extensions are prioritised within the timetable in Section 6.6. These are research outlines whose detailed protocols will evolve.

== 6.1 Perceptual rivalry
<61-perceptual-rivalry>
Can the same PING circuit select a cued input and also switch spontaneously when neither input is cued? This study asks whether one input can dominate the receiver for seconds, spanning many gamma cycles.

Two different MNIST digits would drive PING sender populations A and B. Both senders would project to receiver C and a spiking readout that classifies all ten digits. The network would first learn to recognise isolated inputs through either pathway. All weights would then be frozen, and both digits presented together as conflicting evidence at one visual location. Competition would come from the circuit's existing connections.

In Section 5.1, the competing input sometimes briefly takes over the receiver. #link(<attention-contrast-example>)[Figure 11] shows these interruptions even while the contrast cue stays fixed. The rivalry study asks whether this competition can also produce longer periods of selection followed by spontaneous switches, without changes to the cue or images.

Perceptual rivalry occurs when perception alternates even though the sensory input stays unchanged. In binocular rivalry, incompatible images shown separately to the two eyes alternate in visibility. A dominance episode is a period when the observer mainly sees one image. Qiu and colleagues (2020) \[#link(<ref-40>)[40]\] compared rivalry between gratings and between luminance patches. The patches alternated more slowly and often appeared fused, showing that the outcome need not always be a choice between two distinct images. Carter and Pettigrew (2003) \[#link(<ref-39>)[39]\] compared binocular rivalry with motion-induced blindness, in which targets disappear and reappear against a moving background. Switching rates were correlated across tasks, and average binocular dominance lasted about 2 seconds across 61 observers.

A rivalry model must explain both why one interpretation persists and why it eventually loses dominance. Candidate processes include competition, adaptation---a gradual decline in responsiveness during activity---and random fluctuations. Hohwy and colleagues' (2008) predictive-coding account \[#link(<ref-38>)[38]\] interprets sensory input by comparing predictions with observations. A learned expectation that different objects should not occupy the same location favours one interpretation. Evidence for the suppressed alternative can then destabilise that interpretation. This provides a conceptual account of switching, while leaving its precise neural implementation open.

Wildie and Shanahan (2012) \[#link(<ref-43>)[43]\] modelled a gamma receiver with recurrent E--I feedback and two inputs with equally consistent rhythmic timing. Random fluctuations changed which input controlled the receiver's rhythm, producing switches over seconds. This adjustment of a receiver's rhythm to an input is called entrainment. Harnack and colleagues (2015) \[#link(<ref-44>)[44]\] found that stronger inhibition between competing populations produced bistability: either representation could persist, instead of both remaining active together. These models offer possible links between selection and rivalry. The biological evidence is less direct: Gail and colleagues (2004) \[#link(<ref-45>)[45]\] found perception-related changes in field-potential power and coherence below 30 Hz, rather than in gamma, in awake-monkey V1 during binocular rivalry.

#proposal-card([
#strong[Proposal: Perceptual rivalry]

#strong[Hypothesis:] One input can remain aligned with the receiver's gamma rhythm for many cycles, sustaining its influence until fluctuations allow the competing input to take over.

], [
+ #block(sticky: true, breakable: false)[#strong[Design and comparisons]
  ]
  Two fixed digit images would first be presented continuously for 60 seconds, with no cues or resets of neuronal state. Their expected total input spike rates would be matched. These short recordings would check whether recognisable representations and switching appear. Longer recordings would be needed to estimate how often unusually long dominance episodes occur.

  The readout's spike count for each digit would measure evidence for that digit. We would compare counts from individual complete cycles of C with counts accumulated over 50, 100 or 250 ms, always using past spikes only. Both digits' scores and their difference would be retained, distinguishing dominance, simultaneous representation, weak responses and other-digit answers. Equal scores can reflect either strong responses to both digits or little response to either.

+ #block(sticky: true, breakable: false)[#strong[Measurements and interpretation]
  ]
  Pilot results would set recording lengths before testing new input seeds and independently trained networks. We would measure the distribution of dominance durations, their mean and median, switches per unit time, the fraction of time each digit dominates, and relationships between successive durations. Episodes extending beyond a recording's start or end would be marked as incomplete (censored). Varying digit pairs and swapping senders would reveal pathway biases; isolated digits would measure false switches caused by classification errors. Comparing individual-cycle scores with accumulated scores, and varying dominance thresholds and window lengths, would test whether persistence comes from the network or from smoothing in the readout.

  Qiu and colleagues (2020) \[#link(<ref-40>)[40]\] provide four empirical benchmarks, known as modified Levelt relationships, for how input strength affects rivalry. Strength would be varied by scaling the encoded sensory input. The first relationship predicts that strengthening A while holding B fixed increases the fraction of time A dominates; the test would then reverse their roles. The second predicts that greater imbalance lengthens the stronger input's dominance episodes. We would therefore measure each digit's durations separately as the strength difference grows.

  The third relationship predicts fewer switches as the inputs become less balanced, with the fastest alternation near equal strength. The fourth predicts that strengthening both inputs together increases switching. Both gains would be scaled from a condition with equal dominance, checking whether that balance persists. All tests would use the same dominance rules and counting windows, report mixed and unresolved responses separately, and compare the direction and size of effects across trained networks. Qiu found weaker agreement with the second relationship and substantial fusion, so departures from these benchmarks would also be informative.

  The proposed circuit imposes competition through its wiring. Hohwy's account \[#link(<ref-38>)[38]\] instead includes a learned expectation that distinct objects should not occupy the same location. This experiment would ask whether an existing selection mechanism also produces persistent dominance and switching. How a network learns when objects should compete or coexist, and how expectations recruit that competition, remains a separate question.

+ #block(sticky: true, breakable: false)[#strong[Relevance]
  ]
  Earlier models already produce oscillatory switching and bistability \[#link(<ref-43>)[43], #link(<ref-44>)[44]\]. The contribution here would be to connect those behaviours with cue-directed selection of trained digit representations in one circuit. Comparing its behaviour with Qiu's strength relationships \[#link(<ref-40>)[40]\] would show which aspects of rivalry this selection mechanism can explain and where additional processes are needed. Agreement would support the mechanism as a model of rivalry, while leaving its role in biological perception to be tested.

])
== 6.2 Perceptual binding and grouping
<62-perceptual-binding-and-grouping>
Selection asks which object influences a receiver. Binding asks an additional question: does the receiver preserve which features belong to that object? Recognising that red and vertical are present is insufficient if the red object is actually horizontal.

The task would test whether PING preserves colour--orientation pairings when two objects appear together. #link(<binding-task-inputs>)[Figure 13] contrasts a red vertical object and a blue horizontal object with the opposite pairings. The individual features are unchanged; what differs is which features belong together. The full task would independently choose vertical, horizontal or oblique (slanted) orientations for each colour, including pairs with the same orientation. Objects would exchange locations, and a red or blue cue would ask for that colour's orientation. Shared location tells the network which features belong together; the challenge is to retain and select that pairing at the receiver.

#report-figure("binding-task-inputs", "assets/figure-13-binding-task-inputs.svg", [
#strong[Figure 13. Example inputs for the proposed colour--orientation binding task.] Boxed panels A and B show separate example displays. A contains a red vertical bar and a blue horizontal bar; B reverses these associations. Within each display, both objects appear simultaneously. The illustrated red cue requires a vertical answer for A and a horizontal answer for B. Across trials, the cue would request red or blue, and object locations would exchange. The full task would also include oblique orientations and same-orientation pairs, not shown. The schematic illustrates feature associations rather than specifying the final stimulus geometry. Proposed task, not a result.
])
Singer (1999) \[#link(<ref-46>)[46]\] reviewed the idea that synchrony could label features as belonging to the same object: populations representing those features would fire at coordinated times. Gray and colleagues' (1989) \[#link(<ref-3>)[3]\] finding of stronger synchrony when one continuous bar crossed separate cortical receptive fields helped motivate this account. The observation linked timing to grouping, but did not show that grouping depended on the timing.

Later experiments challenged a simple synchrony account. Thiele and Stoner (2003) \[#link(<ref-47>)[47]\] presented overlapping gratings that macaques perceived as one moving surface or two. Neurons in motion-processing area MT were less synchronised when the gratings formed one surface, contrary to the binding prediction. Palanca and DeAngelis (2005) \[#link(<ref-48>)[48]\] used partly hidden objects to separate grouping from changes in the local image. Spike synchrony depended little on grouping, and gamma field-potential effects varied too much to provide a reliable population signal.

Using magnetoencephalography (magnetic recordings outside the head) and intracranial electrical recordings, Costa and colleagues (2024) \[#link(<ref-49>)[49]\] linked gamma power to separating visual elements and alpha/beta power to combining them. Power measures the strength of an oscillation; synchrony measures coordination between signals. Their result therefore did not directly test whether spike synchrony binds features. Karimian and colleagues' (2026) model of interacting oscillators \[#link(<ref-50>)[50]\] predicted how people separate textured regions and improve with practice. This supported a specific computational account, although human gamma synchrony was not recorded or manipulated.

Shadlen and Movshon (1999) \[#link(<ref-19>)[19]\] argued that a synchrony account must explain both how coordination arises and how a receiving population uses it to identify feature membership. Roelfsema (2023) \[#link(<ref-20>)[20]\] offers an alternative: attention increases firing rates for features belonging to the selected object. The proposed task would compare what timing adds to learned feature pairings, while allowing networks to solve the task through firing rates.

#proposal-card([
#strong[Proposal: Perceptual binding and grouping]

#strong[Hypothesis:] Coordinated gamma timing among populations representing the same object's features helps the receiver preserve colour--orientation pairings, reducing errors when objects compete.

], [
+ #block(sticky: true, breakable: false)[#strong[Design and comparisons]
  ]
  Separate channels would carry colour and orientation information at each location to local E--I populations. These would project to a shared receiver and a readout with three answers: vertical, horizontal or oblique. Input spikes would be generated by independent Poisson processes, so coordinated timing would not be supplied as an object label. Location information would be retained until features could be combined. This allows networks to learn responses to particular feature pairs as well as solutions based on timing; pooling locations too early would remove information needed for the former. The cue would specify colour, never orientation.

  Four architectures would be compared: a loop-on PING circuit; a nonoscillating recurrent rate network, whose neurons have continuously varying activity; a nonoscillating conductance-based SNN with independent random inhibitory inputs (private Poisson inhibition); and a conventional nonlinear artificial neural network (ANN). The private inhibitory event rates and sizes would match the mean and variance of inhibitory conductance in PING training periods with stable statistics. These settings would then stay fixed and be checked on held-out inputs. Replacing E--I feedback also removes shared fluctuations between neurons, so any benefit could not automatically be attributed to gamma alone.

  All models would receive the same location-specific features and cues, with matched noise and observation windows. They would be trained independently with comparable parameter counts and training budgets where feasible; remaining architectural differences would be reported. SNNs would use surrogate gradients \[#link(<ref-35>)[35]\] to train sensory, receiver and readout connections, while local feedback or artificial inhibition stayed fixed. Rate networks and ANNs would use ordinary backpropagation. Training would reward only correct orientation answers. Recordings would check whether each network remained rhythmic or nonrhythmic after training.

+ #block(sticky: true, breakable: false)[#strong[Measurements and interpretation]
  ]
  Evaluation would use new random spike inputs, different input strengths and independently trained networks. Colours, orientation pairs and locations would be balanced so that no single feature or pathway provided a shortcut to the answer. When the objects have different orientations, an incorrect answer could name either the other object's orientation or the unused third orientation. Isolated-object trials would measure ordinary orientation confusions, helping assess whether competition adds errors about which features belong together. Same-orientation trials would check recognition when choosing the wrong colour cannot change the correct answer.

  We would also measure accuracy, the number of training examples needed and sensitivity to distractors. Spiking models would be compared by decision time and total E+I spikes, with artificial inhibitory events counted separately. Estimating total energy would also require the costs of synaptic and other processes.

  If PING improved performance, recorded spikes would be replayed to the receiver to test its use of timing. Shifting each population separately changes alignment between populations while preserving individual spike counts and timing within each train. Shifting all populations together preserves their alignment. A loss of accuracy specifically after separate shifts would support a role for relative timing. Further controls at different frequencies would be needed to identify a specifically gamma-related effect. This comparison tests the alternatives proposed by Singer and Roelfsema \[#link(<ref-46>)[46], #link(<ref-20>)[20]\] while still allowing learned responses to feature pairs.

+ #block(sticky: true, breakable: false)[#strong[Relevance]
  ]
  The binding debate requires explanations of how coordinated activity is generated and how a receiver uses it \[#link(<ref-19>)[19], #link(<ref-20>)[20], #link(<ref-46>)[46]\]. This simple association task states exactly what must be preserved, while allowing both timing-based and rate-based solutions. Comparing architectures would reveal performance differences; error patterns and replay would help determine whether those differences concern feature pairings and relative timing. The wider aim is to identify when timing helps a receiver keep simultaneous objects' features correctly associated.

])
== 6.3 Predictive context and unexpected evidence
<63-predictive-context-and-unexpected-evidence>
Binding asks how a receiver keeps features associated with the right objects. Prediction adds expectations about what will appear. Can those expectations guide transmission while leaving unexpected sensory evidence available?

The task would test whether PING timing helps a network use expectations without losing evidence that contradicts them. Two patches would appear together, each with a striped centre and surrounding texture (#link(<prediction-patches>)[Figure 14]). An earlier cue would predict the centres' orientations, sometimes incorrectly. After the patches disappear, a query would ask for the actual orientation at the left or right centre. Either location could be queried, keeping both relevant. Performance when the cue is wrong would test whether unexpected evidence survives. A short gap before the query would limit memory demands.

#report-figure("prediction-patches", "assets/figure-14-prediction-patches.svg", [
#strong[Figure 14. Competing visual patches in the proposed prediction task.] Both patches have vertical surrounding textures. Given an earlier cue predicting vertical centres at both locations (cue not shown), the left centre matches its surround and fulfils the prediction; the right centre differs from its surround and violates the prediction. Blue outlines identify the central targets for illustration and would not encode expectation or correctness. Across trials, centre--surround agreement and cue validity would vary independently, with target orientations and queried locations balanced. A later location query would request one centre's actual orientation. Competition would be imposed by the shared receiver and its circuit constraints. Schematic of a proposed experiment, not a result.
])
Bastos and colleagues (2012) \[#link(<ref-21>)[21]\] proposed that gamma carries prediction errors---the differences between expected and observed input---from outer cortical layers towards higher processing areas. Their theory mapped predictive-coding equations onto cortical circuits. Vinck and Bosman (2016) \[#link(<ref-22>)[22]\] proposed a different role: neighbouring regions synchronise when their activity is mutually predictable. These accounts make different predictions about how gamma relates to agreement and surprise.

Bastos and colleagues (2020) \[#link(<ref-23>)[23]\] recorded across five monkey cortical areas during memory tasks with repeated or randomly varying objects. Unexpected objects were associated with more spiking and stronger forward gamma influences, towards higher processing areas. Expected objects favoured alpha/beta activity, around 8--30 Hz, and feedback towards earlier areas. These observations motivated predictive routing: expectations change which processing pathways have most influence. They did not uniquely establish that gamma carries a computed prediction-error signal.

#proposal-card([
#strong[Proposal: Predictive context and unexpected evidence]

#strong[Hypothesis:] Gamma cycles provide repeated windows for transmission that context can adjust, reducing expected inputs' influence while keeping unexpected sensory evidence available for an accurate report.

], [
+ #block(sticky: true, breakable: false)[#strong[Design and comparisons]
  ]
  Agreement with the surrounding texture, agreement with the preceding cue and sensory noise would vary independently. For example, a vertical centre could match a vertical surround while contradicting a cue predicting horizontal. We would measure both coordination within local populations and influence on the receiver. This would let us compare Vinck and Bosman's account of spatial predictability \[#link(<ref-22>)[22]\] with Bastos and colleagues' prediction-error and routing accounts \[#link(<ref-21>)[21], #link(<ref-23>)[23]\]. Matching features might increase synchrony, while unexpected features might have greater influence on transmission.

  The study would compare independently trained PING networks with three alternatives: a nonoscillating recurrent E--I spiking network, a nonoscillating recurrent rate network and a nonlinear ANN. All would receive the same location-specific sensory evidence, prediction and query cues, and contextual feedback, with matched observation windows and comparable parameter and training budgets where feasible. Both patches would compete through a shared receiver. Training would reward only correct orientation answers, leaving synchrony and error representations to emerge, if useful. An uninformative predictive cue would provide a control for the value of expectation. Recordings would check the activity regimes. Remaining differences in rates, conductances and shared fluctuations would limit claims about gamma itself.

+ #block(sticky: true, breakable: false)[#strong[Measurements and interpretation]
  ]
  We would test predictive routing by asking whether expectations reduce transmission of particular predicted features and increase transmission of unexpected ones \[#link(<ref-23>)[23]\]. This would not reproduce the theory's assignment of functions to cortical layers or establish a role for slower alpha/beta feedback.

  Across new inputs and trained networks, accuracy would be reported overall, separately for correct and incorrect predictive cues, and by centre--surround agreement and noise level. A cue-only predictor would receive the cue and queried location but no sensory image. It would choose the most common orientation for that combination in the training data, showing how well prediction alone can perform. The number of training examples needed, decision time and sensitivity to distractors would measure the practical benefits and costs.

  Recorded population spikes would be replayed to the receiver, comparing separate shifts that change relative timing with a common shift that preserves it. Spike counts and timing within each train would remain intact. Shifts would stay within matched stimulus periods, preserving observation windows and retaining every spike. An accuracy loss specifically after separate shifts would support a role for relative timing; additional frequency controls would be needed to identify gamma's contribution. A performance advantage alone would establish a benefit of the architecture. Stronger responses to surprising inputs could still reflect retained sensory evidence rather than a separately computed prediction error.

+ #block(sticky: true, breakable: false)[#strong[Relevance]
  ]
  Prediction-error, spatial-predictability and routing accounts give gamma different jobs \[#link(<ref-21>)[21]--#link(<ref-23>)[23]\]. Varying spatial agreement independently of expectation would let us compare their predictions for local synchrony, transmission and retention of sensory information. The practical question is whether expectations improve performance while preserving the evidence needed when those expectations are wrong. Even successful routing would leave open whether the network explicitly computes prediction errors.

])
== 6.4 Memory retention and temporal organisation
<64-memory-retention-and-temporal-organisation>
The prediction task requires brief retention of an input. A later extension could ask how a network recalls several items in the correct order after they disappear. Lisman and Jensen propose that different items become active on successive gamma cycles within a slower theta rhythm \[#link(<ref-24>)[24]\]. Recordings show coordinated gamma activity across memory-related regions \[#link(<ref-25>)[25]\] and gamma bursts accompanying item-related firing \[#link(<ref-26>)[26]\], but do not establish that this timing encodes order.

#strong[Hypothesis:] Different remembered items become active again on separate gamma cycles, while the slower theta rhythm organises their order for recall.

An initial pilot would test symbol recognition and retention through a short blank delay. A possible storage mechanism is synaptic facilitation: recent activity temporarily increases a connection's strength, potentially preserving information between bursts. Comparing slow rhythmic and constant drive in PING would first test theta's role, since gamma is present in both conditions; gamma's own contribution would need separate controls. The sequence task and detailed methods would be developed later, depending on progress with the core studies.

== 6.5 Synaptic plasticity and spike timing
<65-synaptic-plasticity-and-spike-timing>
This prospect is being developed in collaboration with the University of Liège. Synaptic plasticity is a change in connection strength driven by neural activity. Here, the question is whether timing within the gamma cycle produces changes that persist into later trials. Bi and Poo showed that spike order affects whether a connection strengthens or weakens \[#link(<ref-27>)[27]\]. Wespatat and colleagues found that stimulation at different points in an imposed oscillation could also strengthen or weaken connections \[#link(<ref-28>)[28]\].

#strong[Hypothesis:] Gamma rhythms influence whether sensory spikes arrive before or after receiver spikes, favouring lasting strengthening or weakening of particular sensory connections.

A starting model could strengthen sensory connections when the sender fires shortly before the receiver, and weaken them for the reverse order. This is spike-timing-dependent plasticity; local E--I feedback would remain fixed. After learning with inputs at different phases---positions within the gamma cycle---testing at comparable phases would distinguish acquired preferences from immediate timing advantages. Controls would also account for differences in spike counts. Detailed methods would be developed with collaborators; learning the feedback that generates gamma remains a separate question.

== 6.6 Research programme and timetable
<66-research-programme-and-timetable>
The timetable brings the ongoing work and prospective experiments into a programme centred on learned selective communication, separating timing effects from changes in rates and inhibition. It spans December 2026 to the target thesis submission at the end of December 2028. Rivalry is the first proposed extension because it reuses the selection circuit. Its pilots would guide the choice between a full rivalry study and a binding or prediction task; these alternatives share one follow-up allocation. Memory and plasticity remain conditional extensions. The dates below are planning estimates; progress and supervisor discussions will determine which extensions proceed.

#figure(
  align(center)[#table(
    columns: (18%, 13%, 42%, 27%),
    align: (left,left,left,left,),
    table.header([Dates], [Duration], [Work], [Milestone or decision],),
    table.hline(),
    [Dec 2026--Feb 2027], [3 months], [Core: train recognition and reconstruction through both relay pathways; define performance and activity measures (Section 5.2).], [Reliable recognition through either pathway; relay ready for selection tests.],
    [Mar--Jun 2027], [4 months], [Core: test cue-selected digits across new images and networks; assess timing while tracking rates and inhibition (Section 5.2).], [June review: establish selection limits and remaining confounds.],
    [Jul--Sep 2027], [3 months], [Pilot uncued rivalry in the frozen relay; separate network persistence from readout integration (Section 6.1).], [September: choose full rivalry, binding or prediction as the main follow-up.],
    [Oct 2027--Mar 2028], [6 months], [Complete the chosen follow-up with nonoscillating comparisons and timing controls (Sections 6.1--6.3).], [Assess timing contributions, other architectural effects and null results.],
    [Apr--Jun 2028], [3 months], [Core: controls and replication across networks and inputs. Once complete, consider one memory or plasticity pilot, up to 2 months (Sections 6.4--6.5); memory starts with encoding and short-delay retention.], [Consolidate main evidence by June; retain an extension only for a clear, feasible question.],
    [Jul--Sep 2028], [3 months], [Integrate chapter drafts; resolve essential analysis and replication gaps.], [Full thesis draft for supervisor review by end of September.],
    [Oct--Dec 2028], [3 months], [Revise after feedback; check figures and references; prepare submission.], [Submit by end of December 2028.],
  )]
  , kind: table
  )

Methods and results chapters would be drafted alongside each study, with the final six months reserved for consolidation and revision. If training or timing controls remain unresolved at a decision point, effort would stay with the core mechanisms and simpler tasks, reducing extension work.

#pagebreak()
== 6.7 Expected contribution of the remaining PhD
<67-expected-contribution-of-the-remaining-phd>
This prioritised programme addresses the objectives in Section 1: establishing when PING-based feedback improves accuracy--activity trade-offs and selective transmission in learned circuits, and testing whether receivers use relative timing beyond the accompanying rate and inhibitory changes. Independent networks and unfamiliar inputs will determine the scope of any advantage.

The selected rivalry, binding or prediction follow-up would test how far the identified mechanisms extend to persistent selection, feature associations or contextual guidance. Memory and sensory plasticity remain conditional prospects for studying ordered recall and lasting sensory selectivity.

The expected contribution is a reproducible account linking circuit dynamics, represented information and task performance. Common SNNLab implementations and controlled perturbations would distinguish workable architectures from timing that receivers actually use. The thesis would identify what that coordination enables, the conditions supporting it, and the limits revealed when its benefits weaken or disappear.

#pagebreak()
= References
<references>
#enum(start: 1,
[#block(breakable: false)[
​<ref-1> Omar J Ahmed and Sydney S Cash. "Finding synchrony in the desynchronized EEG: the history and interpretation of gamma rhythms." #emph[Frontiers in Integrative Neuroscience] (2013). #link("https://doi.org/10.3389/fnint.2013.00058")[DOI]

]],
[#block(breakable: false)[
​<ref-2> Gonzalo Viana Di Prisco and Walter J. Freeman. "Odor-related bulbar EEG spatial pattern analysis during appetitive conditioning in rabbits." #emph[Behavioral Neuroscience 99(5), 964--978] (1985). #link("https://doi.org/10.1037/0735-7044.99.5.964")[DOI]

]],
[#block(breakable: false)[
​<ref-3> C M Gray, P König, A K Engel, and W Singer. "Oscillatory responses in cat visual cortex exhibit inter-columnar synchronization which reflects global stimulus properties." #emph[Nature] (1989). #link("https://doi.org/10.1038/338334a0")[DOI]

]],
[#block(breakable: false)[
​<ref-4> Pascal Fries, John H. Reynolds, Alan E. Rorie, and Robert Desimone. "Modulation of Oscillatory Neuronal Synchronization by Selective Visual Attention." #emph[Science] (2001). #link("https://doi.org/10.1126/science.1055465")[DOI]

]],
[#block(breakable: false)[
​<ref-5> Christoph Börgers and Nancy Kopell. "Synchronization in Networks of Excitatory and Inhibitory Neurons with Sparse, Random Connectivity." #emph[Neural Computation] (2003). #link("https://doi.org/10.1162/089976603321192059")[DOI]

]],
[#block(breakable: false)[
​<ref-6> Edward O. Mann, Jillian M. Suckling, Norbert Hajos, Susan A. Greenfield, and Ole Paulsen. "Perisomatic Feedback Inhibition Underlies Cholinergically Induced Fast Network Oscillations in the Rat Hippocampus In Vitro." #emph[Neuron 45, 105--117] (2005). #link("https://doi.org/10.1016/j.neuron.2004.12.016")[DOI]

]],
[#block(breakable: false)[
​<ref-7> Vikaas S. Sohal, Feng Zhang, Ofer Yizhar, and Karl Deisseroth. "Parvalbumin neurons and gamma rhythms enhance cortical circuit performance." #emph[Nature] (2009). #link("https://doi.org/10.1038/nature07991")[DOI]

]],
[#block(breakable: false)[
​<ref-8> György Buzsáki and Xiao-Jing Wang. "Mechanisms of Gamma Oscillations." #emph[Annual Review of Neuroscience] (2012). #link("https://doi.org/10.1146/annurev-neuro-062111-150444")[DOI]

]],
[#block(breakable: false)[
​<ref-9> Marlene Bartos, Imre Vida, and Peter Jonas. "Synaptic mechanisms of synchronized gamma oscillations in inhibitory interneuron networks." #emph[Nature Reviews Neuroscience] (2007). #link("https://doi.org/10.1038/nrn2044")[DOI]

]],
[#block(breakable: false)[
​<ref-10> Julia Veit, Richard Hakim, Monika P Jadi, Terrence J Sejnowski, and Hillel Adesnik. "Cortical gamma band synchronization through somatostatin interneurons." #emph[Nature Neuroscience] (2017). #link("https://doi.org/10.1038/nn.4562")[DOI]

]],
[#block(breakable: false)[
​<ref-11> Robert C. Froemke, Michael M. Merzenich, and Christoph E. Schreiner. "A synaptic memory trace for cortical receptive field plasticity." #emph[Nature 450, 425--429] (2007). #link("https://doi.org/10.1038/nature06289")[DOI]

]],
[#block(breakable: false)[
​<ref-12> T. P. Vogels, H. Sprekeler, F. Zenke, C. Clopath, and W. Gerstner. "Inhibitory Plasticity Balances Excitation and Inhibition in Sensory Pathways and Memory Networks." #emph[Science (advance online publication)] (2011). #link("https://doi.org/10.1126/science.1211095")[DOI]

]],
[#block(breakable: false)[
​<ref-13> Xiao-Jing Wang and György Buzsáki. "Gamma Oscillation by Synaptic Inhibition in a Hippocampal Interneuronal Network Model." #emph[The Journal of Neuroscience] (1996). #link("https://doi.org/10.1523/JNEUROSCI.16-20-06402.1996")[DOI]

]],
[#block(breakable: false)[
​<ref-14> Paul Tiesinga and Terrence J. Sejnowski. "Cortical Enlightenment: Are Attentional Gamma Oscillations Driven by ING or PING?." #emph[Neuron] (2009). #link("https://doi.org/10.1016/j.neuron.2009.09.009")[DOI]

]],
[#block(breakable: false)[
​<ref-15> Christoph Börgers and Nancy J. Kopell. "Gamma Oscillations and Stimulus Selection." #emph[Neural Computation] (2008). #link("https://doi.org/10.1162/neco.2007.07-06-289")[DOI]

]],
[#block(breakable: false)[
​<ref-16> Eduarda Susin and Alain Destexhe. "Integration, coincidence detection and resonance in networks of spiking neurons expressing Gamma oscillations and asynchronous states." #emph[PLOS Computational Biology] (2021). #link("https://doi.org/10.1371/journal.pcbi.1009416")[DOI]

]],
[#block(breakable: false)[
​<ref-17> Pascal Fries. "Rhythms for Cognition: Communication through Coherence." #emph[Neuron (author version)] (2015). #link("https://doi.org/10.1016/j.neuron.2015.09.034")[DOI]

]],
[#block(breakable: false)[
​<ref-18> Thomas E. Akam and Dimitri M. Kullmann. "Efficient "Communication through Coherence" Requires Oscillations Structured to Minimize Interference between Signals." #emph[PLoS Computational Biology] (2012). #link("https://doi.org/10.1371/journal.pcbi.1002760")[DOI]

]],
[#block(breakable: false)[
​<ref-19> Michael N. Shadlen and J. Anthony Movshon. "Synchrony Unbound: A Critical Evaluation of the Temporal Binding Hypothesis." #emph[Neuron] (1999). #link("https://doi.org/10.1016/S0896-6273(00)80822-3")[DOI]

]],
[#block(breakable: false)[
​<ref-20> Pieter R. Roelfsema. "Solving the binding problem: Assemblies form when neurons enhance their firing rate---they don't need to oscillate or synchronize." #emph[Neuron] (2023). #link("https://doi.org/10.1016/j.neuron.2023.03.016")[DOI]

]],
[#block(breakable: false)[
​<ref-21> Andre~M. Bastos, W.~Martin Usrey, Rick~A. Adams, George~R. Mangun, Pascal Fries, and Karl~J. Friston. "Canonical Microcircuits for Predictive Coding." #emph[Neuron] (2012). #link("https://doi.org/10.1016/j.neuron.2012.10.038")[DOI]

]],
[#block(breakable: false)[
​<ref-22> Martin Vinck and Conrado A. Bosman. "More Gamma More Predictions: Gamma-Synchronization as a Key Mechanism for Efficient Integration of Classical Receptive Field Inputs with Surround Predictions." #emph[Frontiers in Systems Neuroscience] (2016). #link("https://doi.org/10.3389/fnsys.2016.00035")[DOI]

]],
[#block(breakable: false)[
​<ref-23> André M. Bastos, Mikael Lundqvist, Ayan S. Waite, Nancy Kopell, and Earl K. Miller. "Layer and rhythm specificity for predictive routing." #emph[Proceedings of the National Academy of Sciences] (2020). #link("https://doi.org/10.1073/pnas.2014868117")[DOI]

]],
[#block(breakable: false)[
​<ref-24> John E. Lisman and Ole Jensen. "The Theta-Gamma Neural Code." #emph[Neuron] (2013). #link("https://doi.org/10.1016/j.neuron.2013.03.007")[DOI]

]],
[#block(breakable: false)[
​<ref-25> Laura Lee Colgin, Tobias Denninger, Marianne Fyhn, Torkel Hafting, Tora Bonnevie, Ole Jensen, May-Britt Moser, and Edvard I. Moser. "Frequency of gamma oscillations routes flow of information in the hippocampus." #emph[Nature] (2009). #link("https://doi.org/10.1038/nature08573")[DOI]

]],
[#block(breakable: false)[
​<ref-26> Mikael Lundqvist, Jonas Rose, Pawel Herman, Scott L. Brincat, Timothy J. Buschman, and Earl K. Miller. "Gamma and Beta Bursts Underlie Working Memory." #emph[Neuron] (2016). #link("https://doi.org/10.1016/j.neuron.2016.02.028")[DOI]

]],
[#block(breakable: false)[
​<ref-27> Guo-qiang Bi and Mu-ming Poo. "Synaptic Modifications in Cultured Hippocampal Neurons: Dependence on Spike Timing, Synaptic Strength, and Postsynaptic Cell Type." #emph[The Journal of Neuroscience] (1998). #link("https://doi.org/10.1523/JNEUROSCI.18-24-10464.1998")[DOI]

]],
[#block(breakable: false)[
​<ref-28> Valérie Wespatat, Frank Tennigkeit, and Wolf Singer. "Phase Sensitivity of Synaptic Modifications in Oscillating Cells of Rat Visual Cortex." #emph[The Journal of Neuroscience] (2004). #link("https://doi.org/10.1523/JNEUROSCI.2221-04.2004")[DOI]

]],
[#block(breakable: false)[
​<ref-29> Thomas Donoghue, Matar Haller, Erik J. Peterson, Paroma Varma, Priyadarshini Sebastian, Richard Gao, Torben Noto, Antonio H. Lara, Joni D. Wallis, Robert T. Knight, Avgusta Shestyuk, and Bradley Voytek. "Parameterizing neural power spectra into periodic and aperiodic components." #emph[Nature Neuroscience] (2020). #link("https://doi.org/10.1038/s41593-020-00744-x")[DOI]

]],
[#block(breakable: false)[
​<ref-30> Marius Schneider, Ana Clara Broggini, Benjamin Dann, Athanasia Tzanou, Cem Uran, Swathi Sheshadri, Hansjörg Scherberger, and Martin Vinck. "A mechanism for inter-areal coherence through communication based on connectivity and oscillatory power." #emph[Neuron] (2021). #link("https://doi.org/10.1016/j.neuron.2021.09.037")[DOI]

]],
[#block(breakable: false)[
​<ref-31> Eric Drebitz, Lukas-Paul Rausch, and Andreas K. Kreiter. "Gamma-band synchronization between neurons in the visual cortex is causal for effective information processing and behavior." #emph[Nature Communications] (2025). #link("https://doi.org/10.1038/s41467-025-62732-8")[DOI]

]],
[#block(breakable: false)[
​<ref-32> Gaute T. Einevoll, Alain Destexhe, Markus Diesmann, Sonja Grün, Viktor Jirsa, Marc de Kamps, Michele Migliore, Torbjørn V. Ness, Hans E. Plesser, and Felix Schürmann. "The Scientific Case for Brain Simulations." #emph[Neuron 102, 735--744] (2019). #link("https://doi.org/10.1016/j.neuron.2019.03.027")[DOI]

]],
[#block(breakable: false)[
​<ref-33> Wulfram Gerstner, Werner M. Kistler, Richard Naud, and Liam Paninski. "Neuronal Dynamics: From Single Neurons to Networks and Models of Cognition." #emph[Cambridge University Press] (2014). #link("https://neuronaldynamics.epfl.ch/online/Ch1.S3.html")[Full text]

]],
[#block(breakable: false)[
​<ref-34> Romain Brette, Michelle Rudolph, Ted Carnevale, Michael Hines, David Beeman, James M. Bower, Markus Diesmann, Abigail Morrison, Philip H. Goodman, Frederick C. Harris, Milind Zirpe, Thomas Natschläger, Dejan Pecevski, Bard Ermentrout, Mikael Djurfeldt, Anders Lansner, Olivier Rochel, Thierry Vieville, Eilif Muller, Andrew P. Davison, Sami El Boustani, and Alain Destexhe. "Simulation of networks of spiking neurons: A review of tools and strategies." #emph[Journal of Computational Neuroscience 23, 349--398] (2007). #link("https://pmc.ncbi.nlm.nih.gov/articles/PMC2638500/")[Full text] · #link("https://doi.org/10.1007/s10827-007-0038-6")[DOI]

]],
[#block(breakable: false)[
​<ref-35> Emre O. Neftci, Hesham Mostafa, and Friedemann Zenke. "Surrogate Gradient Learning in Spiking Neural Networks: Bringing the Power of Gradient-Based Optimization to Spiking Neural Networks." #emph[IEEE Signal Processing Magazine (preprint: arXiv:1901.09948v2)] (2019). #link("https://doi.org/10.1109/MSP.2019.2931595")[DOI]

]],
[#block(breakable: false)[
​<ref-36> Pascal Fries. "A mechanism for cognitive dynamics: neuronal communication through neuronal coherence." #emph[Trends in Cognitive Sciences 9, 474--480] (2005). #link("https://doi.org/10.1016/j.tics.2005.08.011")[DOI]

]],
[#block(breakable: false)[
​<ref-37> Jean-Philippe Lachaux, Eugenio Rodriguez, Jacques Martinerie, and Francisco J. Varela. "Measuring phase synchrony in brain signals." #emph[Human Brain Mapping 8, 194--208] (1999). #link("https://doi.org/10.1002/%28SICI%291097-0193%281999%298:4%3C194::AID-HBM4%3E3.0.CO;2-C")[DOI]

]],
[#block(breakable: false)[
​<ref-38> Jakob Hohwy, Andreas Roepstorff, and Karl Friston. "Predictive coding explains binocular rivalry: An epistemological review." #emph[Cognition] (2008). #link("https://doi.org/10.1016/j.cognition.2008.05.010")[DOI]

]],
[#block(breakable: false)[
​<ref-39> Olivia L Carter and John D Pettigrew. "A Common Oscillator for Perceptual Rivalries?." #emph[Perception] (2003). #link("https://doi.org/10.1068/p3472")[DOI]

]],
[#block(breakable: false)[
​<ref-40> S.X. Qiu, C.L. Caldwell, J.Y. You, and J.D. Mendola. "Binocular rivalry from luminance and contrast." #emph[Vision Research] (2020). #link("https://doi.org/10.1016/j.visres.2020.06.006")[DOI]

]],
[#block(breakable: false)[
​<ref-41> György Buzsáki, Costas A. Anastassiou, and Christof Koch. "The origin of extracellular fields and currents --- EEG, ECoG, LFP and spikes." #emph[Nature Reviews Neuroscience] (2012). #link("https://doi.org/10.1038/nrn3241")[DOI]

]],
[#block(breakable: false)[
​<ref-42> David Attwell and Simon B. Laughlin. "An Energy Budget for Signaling in the Grey Matter of the Brain." #emph[Journal of Cerebral Blood Flow & Metabolism] (2001). #link("https://doi.org/10.1097/00004647-200110000-00001")[DOI]

]],
[#block(breakable: false)[
​<ref-43> Mark Wildie and Murray Shanahan. "Establishing communication between neuronal populations through competitive entrainment." #emph[Frontiers in Computational Neuroscience] (2012). #link("https://doi.org/10.3389/fncom.2011.00062")[DOI]

]],
[#block(breakable: false)[
​<ref-44> Daniel Harnack, Udo Alexander Ernst, and Klaus Richard Pawelzik. "A model for attentional information routing through coherence predicts biased competition and multistable perception." #emph[Journal of Neurophysiology] (2015). #link("https://doi.org/10.1152/jn.01038.2014")[DOI]

]],
[#block(breakable: false)[
​<ref-45> Alexander Gail, Hans Joerg Brinksmeyer, and Reinhard Eckhorn. "Perception-related Modulations of Local Field Potential Power and Coherence in Primary Visual Cortex of Awake Monkey during Binocular Rivalry." #emph[Cerebral Cortex] (2004). #link("https://doi.org/10.1093/cercor/bhg129")[DOI]

]],
[#block(breakable: false)[
​<ref-46> Wolf Singer. "Neuronal Synchrony: A Versatile Code for the Definition of Relations?" #emph[Neuron] (1999). #link("https://doi.org/10.1016/S0896-6273(00)80821-1")[DOI]

]],
[#block(breakable: false)[
​<ref-47> Alexander Thiele and Gene Stoner. "Neuronal synchrony does not correlate with motion coherence in cortical area MT." #emph[Nature] (2003). #link("https://doi.org/10.1038/nature01285")[DOI]

]],
[#block(breakable: false)[
​<ref-48> Ben J. A. Palanca and Gregory C. DeAngelis. "Does Neuronal Synchrony Underlie Visual Feature Grouping?" #emph[Neuron] (2005). #link("https://doi.org/10.1016/j.neuron.2005.03.002")[DOI]

]],
[#block(breakable: false)[
​<ref-49> Gabriel Nascimento Costa, Michael Schaum, João Valente Duarte, Ricardo Martins, Isabel Catarina Duarte, João Castelhano, Michael Wibral, and Miguel Castelo-Branco. "Distinct oscillatory patterns differentiate between segregation and integration processes in perceptual grouping." #emph[Human Brain Mapping 45, e26779] (2024). #link("https://doi.org/10.1002/hbm.26779")[DOI]

]],
[#block(breakable: false)[
​<ref-50> Maryam Karimian, Mark Jonathan Roberts, Peter De Weerd, and Mario Senden. "Principles of gamma synchrony predict figure--ground perception in texture stimuli." #emph[eLife 14, RP105482 (Version of Record)] (2026). #link("https://doi.org/10.7554/eLife.105482.3")[DOI]

]]
)

