% LOCAL PREVIEW SHIM ONLY -- approximates elsarticle [preprint,12pt] layout so the
% manuscript can be checked in this sandbox. Submit with the real elsarticle.cls
% (CTAN / Overleaf "Elsevier article" template), which this file does not replace.
\NeedsTeXFormat{LaTeX2e}
\ProvidesClass{elsarticle}[2026/12/08 preview shim]
\DeclareOption*{}
\ProcessOptions\relax
\LoadClass[12pt]{article}
\RequirePackage[a4paper,margin=1in]{geometry}
\RequirePackage[numbers,sort&compress]{natbib}
\RequirePackage{setspace}\onehalfspacing
\RequirePackage{url}
\newcommand{\journal}[1]{\gdef\@journal{#1}}\gdef\@journal{}
\newcommand{\doi}[1]{doi:\url{#1}}
\newcommand{\sep}{\unskip; }
\newcommand{\ead}[2][]{\g@addto@macro\@eads{\ifx\@eads@first\relax\else, \fi#2\gdef\@eads@first{x}}}
\gdef\@eads{}\let\@eads@first\relax
\newcommand{\cortext}[2][]{\gdef\@cortext{#2}}\gdef\@cortext{}
\newcommand{\cormark}[1][]{\textsuperscript{*}}
\gdef\@affils{}
\RequirePackage{pgfkeys}
\pgfkeys{/els/.cd,organization/.store in=\els@org,addressline/.store in=\els@addr,city/.store in=\els@city,postcode/.store in=\els@pc,state/.store in=\els@state,country/.store in=\els@country}
\newcommand{\affiliation}[2][]{\def\els@org{}\def\els@city{}\def\els@state{}\def\els@country{}\pgfkeys{/els/.cd,#2}%
  \protected@xdef\@affils{\@affils\par\noindent\textsuperscript{#1}\textit{\els@org, \els@city, \els@state, \els@country}}}
\newcommand{\corref}[1]{\textsuperscript{*}}
\let\@origauthor\author
\gdef\@authlist{}
\renewcommand{\author}[2][]{\g@addto@macro\@authlist{\ifx\@authlist@first\relax\else, \fi#2\textsuperscript{#1}\gdef\@authlist@first{x}}}
\let\@authlist@first\relax
\newcommand{\orcidlink}[1]{}
\newenvironment{frontmatter}{}{\@makefront}
\renewenvironment{abstract}{\global\setbox\@absbox\vbox\bgroup\hsize\textwidth\noindent\textbf{Abstract}\par\smallskip\noindent\ignorespaces}{\egroup}
\newsavebox\@absbox
\newenvironment{keyword}{\global\setbox\@kwbox\vbox\bgroup\hsize\textwidth\noindent\textit{Keywords:} \ignorespaces}{\egroup}
\newsavebox\@kwbox
\newenvironment{highlights}{\global\setbox\@hlbox\vbox\bgroup\hsize\textwidth\noindent\textbf{Highlights}\begin{itemize}}{\end{itemize}\egroup}
\newsavebox\@hlbox
\def\@makefront{%
  \begin{center}{\LARGE\@title\par}\bigskip{\large\@authlist\par}\end{center}
  {\small\@affils\par\smallskip\noindent\textsuperscript{*}\@cortext\par
   \noindent\textit{E-mail addresses:} \@eads\par}
  \noindent\rule{\textwidth}{0.4pt}\par
  \ifvoid\@hlbox\else\unvbox\@hlbox\par\fi
  \medskip\unvbox\@absbox\par\medskip\unvbox\@kwbox\par
  \noindent\rule{\textwidth}{0.4pt}\par\bigskip}
\newcommand{\vitaeentry}[3]{\par\noindent\begin{minipage}[t]{1in}\vspace{0pt}\includegraphics[width=0.95in]{#1}\end{minipage}\hfill\begin{minipage}[t]{\dimexpr\textwidth-1.15in}\vspace{0pt}\textbf{#2} #3\end{minipage}\par\bigskip}
\endinput
