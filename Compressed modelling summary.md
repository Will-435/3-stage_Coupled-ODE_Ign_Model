# Rolls-Royce MHSIT Project Summary

## 1. Original Project Objective

Rolls-Royce's problem is that **hot-surface ignition temperature is not actually a single constant temperature**.

Historically, an engineer might treat a particular flammable fluid as having one ignition temperature. The brief explains that this can be impractical or inefficient because the temperature at which a leaking fluid can ignite from a hot surface changes with the surrounding conditions.

The project is therefore essentially:

> **Turn existing hot-surface ignition test data into an engineering tool**

that allows an engineer to interrogate that data for the conditions relevant to a particular fire-zone problem.

The desired tool should help with:

- **Preliminary design**
- **Root-cause analysis**

It is not primarily a combustion simulation, Brayton-cycle model, or first-principles derivation of ignition.

---

## 2. What MHSIT Information Rolls-Royce Wants

The key quantity is:

\[
T_{\mathrm{MHSIT}}
\]

the **Minimum Hot Surface Ignition Temperature** under a specified set of conditions.

The brief identifies four variables that affect it:

\[
P,\quad V_{\mathrm{air}},\quad T_{\mathrm{air}},\quad T_{\mathrm{fluid}}
\]

So, mathematically, the underlying problem can be represented as:

\[
T_{\mathrm{MHSIT}} = f(P,V_{\mathrm{air}},T_{\mathrm{air}},T_{\mathrm{fluid}})
\]

This does **not** mean Rolls-Royce explicitly instructed the team to fit this exact mathematical expression. It is simply a clear mathematical statement of the relationship the brief asks the team to interrogate.

There is then a fifth important quantity:

\[
T_{\mathrm{surface}}
\]

This is not the same type of variable.

The four environmental/fluid conditions are used to determine the relevant MHSIT, and then the actual surface temperature is compared with that ignition threshold:

\[
(P,V,T_A,T_F) \rightarrow T_{\mathrm{MHSIT}}
\]

followed by:

\[
T_{\mathrm{surface}} \quad \text{versus} \quad T_{\mathrm{MHSIT}}
\]

---

## 3. What Data Are We Supposed to Use?

The original brief is specifically built around **existing ignition-test data**.

In particular, the presentation discusses existing publicly available experimental data and shows historical kerosene/hot-surface test results associated with the Clodfelter-type approach.

Therefore, the task is fundamentally:

> **Interrogate and interpolate existing experimental ignition data.**

It is not to:

- invent a completely new ignition model from theory;
- carry out new ignition experiments;
- replace the experimental evidence with a purely theoretical model.

The proposed tool shown in the brief takes inputs such as:

- Surface Temperature
- Fluid Temperature
- Air Velocity
- Air Pressure
- Air Temperature

and uses the historical test data to show where that operating condition lies relative to the experimentally determined ignition boundary.

The presentation specifically envisages an output consisting of an **operating point together with an interpolated ignition-threshold curve**, particularly in air-velocity / surface-temperature space.

If possible, the brief also suggests that the tool could eventually accommodate **multiple flammable fluids**.

---

## 4. What Problem Is Rolls-Royce Trying to Solve?

Suppose an engineer has a component whose surface temperature is:

\[
T_s
\]

and there is some flammable aircraft fluid that could encounter it.

Rather than assuming:

> "This fluid always ignites at 500°C"

Rolls-Royce wants something more like:

> "Under these particular pressure, airflow, air-temperature and fluid-temperature conditions, the experimental evidence suggests that the minimum hot-surface ignition temperature is approximately X°C."

This gives the engineer a much more informed basis for assessing the hot-surface ignition hazard.

---

## 5. Why Does Rolls-Royce Care?

The stakes in the introduction are **engine fire safety**.

The presentation places the work within Fire, Ventilation & Drainage and references the requirement that an engine's design and materials should minimise:

- the occurrence of fire;
- the spread of fire;
- the effects of fire;
- hazardous consequences resulting from fire.

The basic chain is therefore:

\[
\text{flammable-fluid leak}
+
\text{hot surface}
\rightarrow
\text{possible ignition}
\rightarrow
\text{engine fire / hazardous engine effects}
\]

At the same time, Rolls-Royce does not simply want every component designed around one excessively conservative constant ignition temperature.

The brief notes that doing so can be **impractical and inefficient**.

So there are two competing engineering goals:

\[
\boxed{\text{Safety}}
\]

and

\[
\boxed{\text{Efficient and practical engine packaging/design}}
\]

Better MHSIT modelling should support both.

---

## 6. Modelling Priorities Implied by the Brief

The number-one priority should **not** be:

\[
\boxed{\text{highest possible } R^2}
\]

or:

> "What is the most sophisticated machine-learning model we can build?"

The model is intended to inform a **fire-safety engineering decision**.

The modelling priorities should therefore be:

### 1. Fidelity to the Experimental Evidence

The model must represent what the actual MHSIT experiments show.

If a mathematically elegant function contradicts the experimental data, it is not useful.

The correct philosophy is:

\[
\boxed{\text{data first, model second}}
\]

### 2. Do Not Pretend to Know What the Experiments Do Not Show

If an engineer requests an operating condition inside a well-tested region, interpolation may be reasonable.

If the requested condition lies far outside the experimental test envelope, the tool should **not confidently invent an MHSIT value**.

The tool should distinguish between:

- **well-supported interpolation**
- **weakly supported prediction**
- **extrapolation**

### 3. Quantify Uncertainty

Returning a precise MHSIT value without context can imply more certainty than the data support.

A better output would include:

- the predicted MHSIT;
- an uncertainty interval;
- a measure of experimental-data support;
- an extrapolation warning where necessary.

### 4. Preserve Traceability

An engineer should ideally be able to understand:

> **Why has the model given me this answer?**

For example:

- which experimental dataset supports it;
- where the requested operating conditions lie relative to the test data;
- what interpolation has taken place;
- which input variables are driving the result;
- whether the prediction lies inside the validated experimental domain.

### 5. Correctly Represent Nonlinear Relationships

Interpretability does not mean forcing every relationship into a straight line.

The goal should be:

\[
\boxed{\text{the simplest model that adequately represents the evidence}}
\]

### 6. Generalisation Matters More Than Perfect Training Fit

The model should not merely redraw the graphs from which its training data were extracted.

It needs to estimate MHSIT at **intermediate operating conditions**.

Validation should therefore ask:

> If experimental observations are hidden from the model, can it reproduce them reasonably accurately?

### 7. Usability

The original project asks for a tool that engineers can interrogate.

The final system should allow the engineer to:

- input operating conditions;
- view the predicted MHSIT;
- see where the operating point lies relative to the ignition boundary;
- understand the confidence or data support behind the result;
- recognise when extrapolation is occurring.

The original presentation suggested a MATLAB implementation and graphical display.

---

## 7. What the Original Brief Does Not Require

From the original Rolls-Royce brief alone, the project does **not** explicitly require the team to:

- construct a Brayton-cycle model;
- model compressor or turbine thermodynamics;
- build a CFD model;
- use a GAM;
- use SHAP;
- use machine learning;
- use logistic regression;
- derive an ignition probability;
- create synthetic data;
- divide the engine into particular compartments.

These are **subsequent modelling decisions or possible extensions**, not original project requirements.

The core Rolls-Royce requirement is:

\[
\boxed{\text{Existing MHSIT experimental data}}
\]

\[
\downarrow
\]

\[
\boxed{\text{Interrogate / interpolate for specified fire-zone conditions}}
\]

\[
\downarrow
\]

\[
\boxed{\text{Useful ignition-threshold information for an engineer}}
\]

---

## 8. Overall Modelling Philosophy

The project can be summarised by one central modelling principle:

> **Build the most defensible interpolation of the available experimental MHSIT evidence, and make very clear how strongly the evidence supports each prediction.**

The modelling priorities should therefore be, in order:

1. **Correct and traceable experimental data**
2. **Understanding the experimental domain**
3. **Accurate interpolation within that domain**
4. **Uncertainty and data-support information**
5. **Validation against withheld experimental data**
6. **Interpretability**
7. **Additional model sophistication only where justified**

The intended use is to support decisions about **hot-surface ignition hazards in aircraft engine fire zones**.

At the same time, the brief positions the tool as a **preliminary-design and root-cause-analysis tool**, so it should not be presented as a standalone certification method or definitive fire-safety decision system.
