% LOCAL PREVIEW SHIM ONLY -- approximates the Springer Nature sn-jnl [sn-basic] single-column
% layout so the manuscript can be checked here. Submit with the official sn-jnl.cls from the
% Springer Nature LaTeX template, which this file does not replace.
\NeedsTeXFormat{LaTeX2e}
\ProvidesClass{sn-jnl}[2026/12/09 preview shim]
\DeclareOption*{}
\ProcessOptions\relax
\LoadClass[11pt]{article}
\RequirePackage[a4paper,margin=1in]{geometry}
\RequirePackage{url}
\RequirePackage{setspace}\setstretch{1.2}
\renewcommand{\@biblabel}[1]{#1.}
\newcommand{\fnm}[1]{#1}\newcommand{\sur}[1]{#1}
\newcommand{\orgdiv}[1]{#1}\newcommand{\orgname}[1]{#1}\newcommand{\orgaddress}[1]{#1}
\newcommand{\city}[1]{#1}\newcommand{\state}[1]{#1}\newcommand{\country}[1]{#1}
\gdef\@authlist{}\gdef\@emails{}\gdef\@affils{}
\let\@first\relax
\renewcommand{\author}{\@ifstar{\@sauthor{*}}{\@sauthor{}}}
\newcommand{\@sauthor}[1]{\@ifnextchar[{\@sauthorc{#1}}{\@sauthorc{#1}[]}}
\def\@sauthorc#1[#2]#3{\g@addto@macro\@authlist{\ifx\@first\relax\else, \fi#3\textsuperscript{#2#1}\gdef\@first{x}}}
\newcommand{\email}[1]{\g@addto@macro\@emails{#1; }}
\newcommand{\affil}{\@ifstar{\@affil}{\@affil}}
\newcommand{\@affil}[2][]{\g@addto@macro\@affils{\par\noindent\textsuperscript{#1}#2}}
\renewcommand{\abstract}[1]{\gdef\@abs{#1}}
\newcommand{\keywords}[1]{\gdef\@kw{#1}}
\renewcommand{\maketitle}{%
  \begin{center}{\LARGE\bfseries\@title\par}\bigskip{\large\@authlist\par}\end{center}
  \ifx\@authlist\@empty\else{\small\@affils\par\smallskip\noindent\textsuperscript{*}Corresponding author.\par
   \noindent E-mail: \@emails\par}\fi\bigskip
  \noindent{\bfseries Abstract} \@abs\par\smallskip
  \noindent{\bfseries Keywords:} \@kw\par\bigskip}
\newcommand{\backmatter}{}
\newcommand{\bmhead}[1]{\par\medskip\noindent{\bfseries #1}\par}
\endinput
