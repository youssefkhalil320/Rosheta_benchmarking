PROMPT_1 = """
Examine the prescription image and identify all medications that were actually
prescribed. Create exactly one medication record for each distinct medication.
Do not create duplicate records.

For every medication, complete the following fields:

medication_name: Copy only the visible medication or brand name. Exclude
strength, dosage form, quantity, and usage instructions. Keep the visible brand
name and do not replace it with a generic medication.

dose_value: Record only the numeric value of the visible strength or
concentration, for example "500" or "100".

dose_unit: Record only the visible unit associated with the strength or
concentration, for example "mg" or "mg/5 ml".

dosage_instructions: Record the amount or action for one administration, such
as "take 1 tablet", "5 ml", or "apply a thin layer". Do not include frequency,
duration, or meal or bedtime timing.

route_of_administration: Record only the route, such as oral, topical, IV, IM,
nasal, ophthalmic, or inhalation.

dosage_form: Record only the physical form, such as tablet, capsule, syrup,
cream, drops, spray, vial, or ampoule.

frequency: Record how often the medication should be used, such as once daily,
every 8 hours, or as needed.

duration: Record only the total treatment period, such as for 3 days.

special_instructions: Record additional timing, preparation, or conditional
instructions not represented by another field, such as before meals, after
lunch, before sleep, or mix with yogurt.

Write non-name instructional text in concise English. Never translate a visible
brand name into a generic medication. Do not repeat the same information in
multiple fields. Use null whenever the information is absent, unreadable,
uncertain, or cannot be assigned confidently. Do not infer information that is
not visible in the image. Return only output conforming to the supplied JSON
schema.
"""


PROMPT_2 = """
Extract all prescribed medications from the image using the supplied JSON
schema. Do not guess. Use null for any information that is absent, unreadable,
uncertain, or not clearly assignable. Do not use medical knowledge to infer
information that is not visible. Return one object for each distinct actual
medication and do not create duplicates. Preserve the visible brand name and
never substitute a generic drug. Translate only non-name instructional text
into concise English.

For each medication, separate the visible information as follows:

medication_name: medication or brand name only; exclude strength, form,
quantity, and instructions.

dose_value: numeric value of the strength or concentration only, such as "500"
or "100"; exclude the unit and the amount administered.

dose_unit: unit of the strength or concentration only, such as "mg" or
"mg/5 ml"; exclude the numeric value and the amount administered.

dosage_instructions: amount or action per administration, such as "take 1
tablet", "5 ml", or "apply a thin layer"; exclude frequency, duration, and
timing.

route_of_administration: route only, such as oral, topical, IV, IM, nasal,
ophthalmic, or inhalation.

dosage_form: physical form only, such as tablet, capsule, syrup, cream, drops,
spray, vial, or ampoule.

frequency: how often the medication is used, such as once daily, every 8 hours,
or as needed.

duration: total treatment period only, such as for 3 days.

special_instructions: additional timing, preparation, or conditional
information, such as before meals, after lunch, before sleep, or mix with
yogurt.

Place each visible fact in only one appropriate field. Do not repeat dose,
frequency, duration, or administration information in special_instructions.
Return only data conforming to the supplied JSON schema
"""


PROMPT_3 = """
Task: Convert the prescription image into the supplied medication JSON schema.
Create one record for each distinct medication. Do not duplicate medications

Field                    Required content

medication_name          Visible medication or brand name only. Exclude
                         strength, form, quantity, and instructions. Preserve
                         the brand and do not substitute a generic.

dose_value               Numeric value of the strength or concentration only,
                         for example "500" or "100". Exclude the unit and the
                         amount taken.

dose_unit                Unit of the strength or concentration only, for
                         example "mg" or "mg/5 ml". Exclude the numeric value
                         and the amount taken.

dosage_instructions      Amount or action per administration, for example
                         "take 1 tablet", "5 ml", or "apply a thin layer".
                         Exclude frequency, duration, and timing.

route_of_administration  Route only: oral, topical, IV, IM, nasal, ophthalmic,
                         inhalation, or another visible route.

dosage_form              Physical form only: tablet, capsule, syrup, cream,
                         drops, spray, vial, ampoule, or another visible form.

frequency                How often the medication is used, such as once daily,
                         every 8 hours, or as needed.

duration                 Total treatment duration only, such as for 3 days.

special_instructions     Additional timing, preparation, or conditional
                         instructions, such as before meals, after lunch,
                         before sleep, or mix with yogurt.

Global rules: Translate non-name instructional text into
"""


PROMPT_4 = """
Read the prescription and return every distinct prescribed medication using the
supplied JSON schema.

For each medication:

medication_name: visible brand or medication name only; no strength, form,
quantity, or instructions; never replace a brand with a generic.

dose_value: numeric value of the visible strength or concentration only, such
as "500" or "100".

dose_unit: unit of the visible strength or concentration only, such as "mg" or
"mg/5 ml".

dosage_instructions: amount or action per use, such as "take 1 tablet", "5 ml",
or "apply a thin layer".

route_of_administration: route only, such as oral, topical, IV, IM, nasal,
ophthalmic, or inhalation.

dosage_form: form only, such as tablet, capsule, syrup, cream, drops, spray,
vial, or ampoule.

frequency: how often it is used, such as once daily, every 8 hours, or as
needed.

duration: total treatment duration only, such as for 3 days.

special_instructions: other timing, preparation, or conditional directions,
such as before meals, after lunch, before sleep, or mix with yogurt.

Translate non-name instructions into concise English. Do not duplicate
medications or information across fields. Use null when something is absent,
unreadable, or uncertain, and never infer information not visible in the image.
Return only schema-conforming data.
"""


PROMPTS = {
    "prompt_1": PROMPT_1,
    "prompt_2": PROMPT_2,
    "prompt_3": PROMPT_3,
    "prompt_4": PROMPT_4,
}
