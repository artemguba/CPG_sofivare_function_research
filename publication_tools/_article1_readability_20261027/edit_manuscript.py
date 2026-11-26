from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent.parent
WORK = Path(__file__).resolve().parent
OUT = ROOT / 'Guba_Differential_method_1_EN_20261027_edited'
source = (WORK / 'active_source.tex').read_text(encoding='utf-8')

introduction = r'''\section{Introduction}
\label{sec1}

Central pattern generators (CPGs) are neural circuits that generate rhythmic activity underlying locomotion, respiration, and mastication in vertebrates~\cite{Marder2001}. Their capacity to coordinate rhythmic output and integrate sensory feedback makes them useful models for bio-inspired robotic control~\cite{Ijspeert2008,Thandiackal2021}.

CPG models range from coupled nonlinear oscillators to spiking neural networks. Classical Matsuoka models use mutual inhibition to generate antiphase oscillations~\cite{Matsuoka1985,Matsuoka1987}; other approaches employ phase generators or hierarchical networks~\cite{Righetti2006a,Szczecinski2017}. Such models reproduce locomotor patterns and gait transitions in animals and robots~\cite{Ijspeert2007,Crespi2008,Yu2013}, although empirical parameter tuning can limit insight into neuronal mechanisms~\cite{Sproewitz2008}. Spiking models instead allow cellular properties and network connectivity to be related to the resulting dynamics~\cite{Zharinov2022}. The Izhikevich formalism combines a range of neuronal firing patterns with computational efficiency~\cite{Izhikevich2003,Izhikevich2008}, while modular CPG architectures incorporate spinal reflex pathways~\cite{Rybak2002,Rybak2006,Rybak2015}. Spiking implementations are also compatible with neuromorphic platforms~\cite{Mikhaylov2020,Gordleeva2024,Alyaev2025}.

Selecting inputs for a spiking CPG requires more than finding one parameter set that produces a target rhythm. Previous studies have examined selected operating regimes~\cite{Wang2019,Korkmaz2021}, bifurcations~\cite{Serrano2024}, and implementations on specific neuromorphic platforms~\cite{Angelidis2021,RostroGonzalez2015}. Nonlinearity, multistability, and the size of the parameter space complicate broader exploration~\cite{Ruiz2024,Calim2018}. When a CPG drives muscle actuators, the relevant output is the generated force, whose timing and overlap need to be assessed directly. Moreover, a satisfactory constant-input state does not establish the response to a transition from another state.

Phase-locking value (PLV) measures the consistency of the phase difference between signals~\cite{Lachaux1999,Celka2007} and has been used in neural recordings and spiking-network analysis~\cite{Selvamani2026,Lowet2016}. High PLV alone does not specify an antiphase relationship or limited overlap of muscle forces. We therefore assess force regularity, overlap, and peak timing separately, and interpret Hilbert phase only when the waveform supports phase estimation.

Here, we map two mean input currents in a closed-loop spiking CPG and muscle model implemented in SpikingNN. We identify discrete constant-current operating points using repeated simulations and integration-step checks, examine high-current force profiles with a current--noise factorial design, and analyse previously tested directed current steps. The study concerns constant drive and piecewise-constant switching; it does not evaluate periodic stimulation, afferent-weight scans, or a feedback controller. The resulting map distinguishes sampled operating points from untested intermediate currents and transitions.

'''

methods = source[source.index(r'\subsection{CPG configuration and muscle model}'):source.index(r'\section{Results}')]
methods = r'''\section{Materials and Methods}
\label{sec:methods}
\label{current:sec:additional_methods}

The methods below specify the model and analysis used for the constant-current maps and directed switching results. All synaptic and afferent gains remained fixed during these protocols. Only the two applied drives, and the noise settings in the designated control experiments, were varied.

''' + methods
methods = methods.replace(r'\subsection{CPG configuration and muscle model}', r'\subsection{Neural network and muscle model}')
methods = methods.replace(r'\subsection{Numerical implementation}', r'\subsection{Numerical integration and input noise}')
methods = methods.replace(r'\subsection{Muscle-output measures and selection of operating points}', r'\subsection{Muscle force and phase measures}')

# Define force normalization and overlap once, immediately before other measures.
overlap_start = methods.index(r'\subsection{Mathematical interpretation of force overlap}')
relaxation_start = methods.index('We also considered the two relaxation stages', overlap_start)
overlap = methods[overlap_start:relaxation_start]
overlap = overlap[overlap.index('The overlap index'):]
overlap = r'\label{current:sec:overlap_interpretation}' + '\n\n' + overlap
methods = methods[:overlap_start] + r'\subsection{Local relaxation of the muscle actuator}' + '\n\n' + methods[relaxation_start:]
measure_anchor = r'\label{current:sec:output_measures}'
methods = methods.replace(measure_anchor, measure_anchor + '\n\n' + overlap)
methods = methods.replace('The overlap index $C$ has a direct interpretation in terms of the shapes of the two force signals. Let $u$ and $v$ denote the forces after the normalisation used in the analysis code, based on the 5th and 95th percentiles and clipped to the interval $[0,1]$.', 'For each force, we subtracted its 5th percentile, divided by the difference between its 95th and 5th percentiles, and clipped the result to $[0,1]$. Let $u$ and $v$ denote the normalised flexor and extensor signals. The overlap index $C$ is the ratio of their mean pointwise minimum to their mean pointwise maximum.')
methods = methods.replace(' For active signals, we also calculated frequency, the coefficient of variation of the peak-to-peak period, the amplitudes of both forces, and an overlap index $C$, defined as the ratio of the mean pointwise minimum to the mean pointwise maximum of the normalised forces.', ' Force amplitudes were also retained as output measures.')
methods = methods.replace('The practical selection target was active, regular output from both muscles, with limited force overlap and peaks close to antiphase.', r'\subsection{Operational classes and confirmed operating points}' + '\n\n' + 'The selection target was active, regular output from both muscles, with limited force overlap and peaks close to antiphase.')
methods = methods.replace('For input component $k$, the relative-noise rule was $\\sigma_k=0.05\\max(|J_k|,1)$; changing the current therefore also changed the noise level. ', 'The relative-noise protocol followed Eq.~\\eqref{current:eq:noise}. ')
methods = methods.replace('Under the relative-noise protocol, $\\sigma_k=0.05\\max(|J_k|,1)$, so mean current and noise changed together.', 'Under the relative-noise protocol, mean current and noise changed together, as specified in Section~\\ref{current:sec:numerical_implementation}.')
methods = methods.replace('We also considered the two relaxation stages', 'We considered the two relaxation stages')

# Keep the implemented afferent equations readable at manuscript width.
afferents_old = r'''\begin{equation}
fb_{\mathrm{Ia}}=\frac{\max(v_m,0)}{L_{\mathrm{th}}},\quad
fb_{\mathrm{II}}=\frac{\max(L-L_{\mathrm{th}},0)}{L_{\mathrm{th}}},\quad
fb_{\mathrm{Ib}}=\frac{\max(F-F_{\mathrm{th}},0)}{F_{\mathrm{th}}},
\label{current:eq:afferents}
\end{equation}'''
afferents_new = r'''\begin{equation}
\begin{aligned}
fb_{\mathrm{Ia}}&=\frac{\max(v_m,0)}{L_{\mathrm{th}}}, &
fb_{\mathrm{II}}&=\frac{\max(L-L_{\mathrm{th}},0)}{L_{\mathrm{th}}},\\[4pt]
fb_{\mathrm{Ib}}&=\frac{\max(F-F_{\mathrm{th}},0)}{F_{\mathrm{th}}}.
\end{aligned}
\label{current:eq:afferents}
\end{equation}'''
assert afferents_old in methods
methods = methods.replace(afferents_old, afferents_new)

preamble = source[:source.index(r'\section{Introduction}')]
layout = r'''
% Reader-oriented A4 manuscript layout; Springer source and bibliography retained.
\geometry{a4paper,bindingoffset=0mm,left=25mm,right=25mm,top=24mm,bottom=25mm,footskip=12mm}
\makeatletter
\renewcommand\normalsize{\@setfontsize\normalsize{11bp}{14bp}\abovedisplayskip=9pt plus2pt minus2pt\belowdisplayskip=9pt plus2pt minus2pt\abovedisplayshortskip=4pt plus2pt\belowdisplayshortskip=6pt plus2pt minus2pt}
\renewcommand\small{\@setfontsize\small{9.5bp}{12bp}}
\renewcommand\footnotesize{\@setfontsize\footnotesize{9bp}{11bp}}
\renewcommand\abstractfont{\reset@font\fontsize{10bp}{12.5bp}\selectfont\leftskip=0pt\rightskip=0pt\parfillskip=0pt plus1fil}
\renewcommand\keywordfont{\reset@font\fontsize{9.5bp}{12bp}\selectfont\leftskip=0pt\rightskip=0pt plus.5fill}
\makeatother
\captionsetup{font=small,labelfont=bf,justification=justified,singlelinecheck=false,skip=7pt}
\setlength{\textfloatsep}{16pt plus3pt minus3pt}
\setlength{\intextsep}{15pt plus3pt minus3pt}
\setlength{\floatsep}{14pt plus3pt minus3pt}
\setlength{\parskip}{2pt}
\setlength{\parindent}{1.2em}
\setlength{\tabcolsep}{9pt}
\renewcommand{\arraystretch}{1.15}
\hypersetup{colorlinks=true,linkcolor=black,citecolor=black,urlcolor=blue}
'''
preamble = preamble.replace(r'\begin{document}', layout + '\n' + r'\begin{document}')
tail = source[source.index(r'\section{Results}'):]
text = preamble + introduction + methods + tail

# Use native-width vector figures, never graphics extending into margins.
text = re.sub(r'\\makebox\[\\linewidth\]\[c\]\{(\\includegraphics\[[^]]*\]\{[^}]+\})\}', r'\1', text)
text = text.replace('width=180mm', r'width=\linewidth')
text = re.sub(r'\n\s*\n\s*\n', '\n\n', text)
text = text.replace('realizations', 'realisations').replace('characterizes', 'characterises')
text = '% Edited manuscript 27 October 2026.\n' + text
(OUT / 'sn-article.tex').write_text(text, encoding='utf-8', newline='\n')
(WORK / 'methods_edited.tex').write_text(methods, encoding='utf-8')
print('Methods words before / after:', len((WORK/'methods_original_active.tex').read_text(encoding='utf-8').split()), len(methods.split()))
print('Consolidated manuscript saved')
