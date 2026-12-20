# QA scenario

With capacity for 200 extra inspections among 1,000 modules, compare defect capture in the highest ranked 200 against a random selection (20% expected capture). Assume equal effort. False alarms cost time and misses lose inspection opportunities. Retain mandatory testing for every module.


# Business Context

Software defects can cause service interruptions, delayed
releases, additional development costs and reduced customer
confidence.

Software quality assurance teams have limited resources.
DefectIQ investigates whether machine learning can help
these teams prioritize modules for additional inspection.

# Intended Users

- Software developers
- Quality assurance engineers
- Software testers
- Engineering managers
- Project managers

# Industry Applications

## Banking

Banking applications contain modules responsible for
transactions, authentication and financial calculations.
Defect prediction could support prioritizing additional
reviews of potentially risky modules.

## Healthcare

Hospital management systems contain modules responsible
for patient records, appointments and medication management.
Risk-based prioritization could support additional software
verification without replacing mandatory safety testing.

## E-commerce

Online shopping platforms contain modules responsible for
payments, inventory and order processing. Predictive
analysis could help teams allocate additional review effort
before releasing software updates.

## Business Scenario

Assume a company has 1,000 software modules but can perform
additional detailed inspections on only 200.

Using the JM1 defect prevalence of approximately 19.35% as
an illustrative assumption, random selection would identify
approximately 39 defective modules on average.

A useful prediction model would attempt to improve this
inspection yield by ranking potentially defective modules
higher.

This example represents a hypothetical business scenario,
not a measured deployment result.

## Cost of Prediction Errors

False positives create unnecessary review effort.

False negatives represent missed opportunities to inspect
modules with recorded defects.

The appropriate review threshold depends on the relative
consequences of missed defects and additional inspections.

## Potential Business Value

- Better allocation of additional testing resources.
- Improved prioritization of code reviews.
- Increased visibility into potentially risky modules.
- More informed quality assurance decisions.

## Limitations

DefectIQ does not locate or repair the specific defect.
The model supports review prioritization rather than
replacing software testing.

Actual financial savings and productivity improvements
would require evaluation in a real organizational environment.