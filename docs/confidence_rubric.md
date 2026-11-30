# Confidence Rubric

> How architect-review-ai assigns confidence to findings. Code uses these
> definitions; human reviewers should understand them. This milestone documents
> the rubric only — scoring is not implemented yet.

## Evidence Types

### Verified
Data read **directly** from a supplied input (floor plan dimension, brief
statement, file metadata), with a source reference identifying the file and
location.

"Verified" means it was accurately extracted from the input.  It does **not**
mean it was checked against the physical building.

### Derived Measurement
A value **calculated** from supplied data.  The derivation must record:
- Every input value used (with source references)
- The calculation method (formula or tool)

A derived measurement is **never** more reliable than its weakest input.

### Assumption
A named value or interpretation that the input **does not establish**.  Examples:
- A default clearance threshold applied because the brief does not specify one
- An inferred room function when no label is present
- A cardinal direction when no north arrow is supplied

Assumptions must be explicitly named and surfaced to the reviewer.

---

## Confidence Labels

### High
All required inputs are present and reliable.  Support is verified evidence or
derivations from verified evidence.  No material assumption or open question
affects the finding.

### Medium
Support is mostly reliable, but the finding depends on **one** material named
assumption or has a non-critical input gap.

### Low
The finding depends on visual interpretation, uncertain input, or **multiple**
material assumptions.

### Not Assessable
A required input is missing or contradictory.  No confidence can be assigned.
The system must either:
- **Block the claim** (do not emit the finding), or
- **Report it as unverifiable** with a clear explanation of what is missing.

---

## Application Rules

1. When several rules apply, use the **most restrictive** label.
2. A derived measurement inherits the confidence of its **weakest input**.
3. Findings that depend on image or PDF interpretation (without geometric
   confirmation) are at most **Low** confidence.
4. Missing or contradictory inputs → **Not Assessable**.  Do not guess.
5. Clearance thresholds from project defaults are always labelled as
   **Assumptions**, not building-code citations.
