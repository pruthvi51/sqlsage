"""
Canonical CareLake Enterprise Clinical & Financial Data Warehouse Catalog.

Provides a single source of truth for:
1. 24-table enterprise healthcare relational schema (typed columns, descriptions, PK/FK constraints).
2. Foreign-key join topology for NetworkX Steiner tree subgraph extraction.
3. Clinical/financial categorical domain values & colloquial synonyms (ICD-10, LOINC, RxNorm, SNOMED, billing).
4. Deterministic, idempotent synthetic longitudinal DuckDB seeding (~220+ rows across core clinical & warehouse tables).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
import duckdb


@dataclass(frozen=True)
class ColumnSpec:
    name: str
    dtype: str
    description: str
    is_pk: bool = False
    sample_values: tuple[str, ...] = ()


@dataclass(frozen=True)
class ForeignKeySpec:
    from_table: str
    from_col: str
    to_table: str
    to_col: str
    weight: float = 1.0

    @property
    def join_condition(self) -> str:
        return f"{self.from_table}.{self.from_col} = {self.to_table}.{self.to_col}"


@dataclass(frozen=True)
class TableSpec:
    name: str
    domain: str
    description: str
    columns: tuple[ColumnSpec, ...]
    aliases: tuple[str, ...] = ()

    @property
    def column_names(self) -> list[str]:
        return [c.name for c in self.columns]


@dataclass(frozen=True)
class DomainValueSpec:
    table: str
    column: str
    canonical_value: str
    label: str
    aliases: tuple[str, ...] = field(default_factory=tuple)


# ---------------------------------------------------------------------------
# 1. Canonical 24-Table CareLake Enterprise Warehouse Schema
# ---------------------------------------------------------------------------

CARELAKE_TABLES: tuple[TableSpec, ...] = (
    # --- Core Clinical, Claims & Analytical Mart Tables (9 tables) ---
    TableSpec(
        name="patients",
        domain="Core Clinical",
        description="Master patient index storing demographics, birth dates, residential geography, and primary payer attribution.",
        aliases=("patient", "patients", "demographics", "member", "members", "registry", "beneficiary"),
        columns=(
            ColumnSpec("patient_id", "VARCHAR", "Unique master patient identifier (e.g., 'p-1')", is_pk=True),
            ColumnSpec("first_name", "VARCHAR", "Patient legal given first name"),
            ColumnSpec("last_name", "VARCHAR", "Patient legal family surname"),
            ColumnSpec("birth_date", "DATE", "Date of birth in ISO YYYY-MM-DD format"),
            ColumnSpec("gender", "VARCHAR", "Administrative sex code", sample_values=("F", "M")),
            ColumnSpec("race", "VARCHAR", "OMB standardized race category", sample_values=("WHITE", "BLACK", "ASIAN", "HISPANIC", "OTHER")),
            ColumnSpec("ethnicity", "VARCHAR", "Hispanic or Latino ethnicity indicator", sample_values=("NON_HISPANIC", "HISPANIC")),
            ColumnSpec("zip_code", "VARCHAR", "5-digit residential postal ZIP code", sample_values=("02138", "02139", "02115", "10001", "94107")),
            ColumnSpec("state", "VARCHAR", "2-letter US residential state code", sample_values=("MA", "NY", "CA", "IL")),
            ColumnSpec("primary_payer_id", "VARCHAR", "Foreign key to primary health insurance payer"),
        ),
    ),
    TableSpec(
        name="encounters",
        domain="Core Clinical",
        description="Hospital admissions, emergency department visits, ambulatory appointments, and length-of-stay records.",
        aliases=("encounter", "encounters", "visit", "visits", "admission", "admissions", "stay", "stays", "hospitalization"),
        columns=(
            ColumnSpec("encounter_id", "VARCHAR", "Unique clinical encounter identifier", is_pk=True),
            ColumnSpec("patient_id", "VARCHAR", "Foreign key referencing patients.patient_id"),
            ColumnSpec("provider_id", "VARCHAR", "Attending clinician referencing providers.provider_id"),
            ColumnSpec("organization_id", "VARCHAR", "Care facility referencing organizations.organization_id"),
            ColumnSpec("payer_id", "VARCHAR", "attributed payer referencing payers.payer_id"),
            ColumnSpec("encounter_class", "VARCHAR", "Clinical setting classification", sample_values=("INPATIENT", "EMERGENCY", "AMBULATORY", "URGENTCARE", "WELLNESS")),
            ColumnSpec("total_claim_cost", "DOUBLE", "Total institutional and professional encounter cost in USD"),
            ColumnSpec("payer_coverage", "DOUBLE", "Amount reimbursed by primary payer in USD"),
            ColumnSpec("length_of_stay_hours", "DOUBLE", "Encounter duration from admission to discharge in hours"),
            ColumnSpec("start_time", "TIMESTAMP", "Admission or encounter check-in timestamp"),
            ColumnSpec("stop_time", "TIMESTAMP", "Discharge or encounter completion timestamp"),
            ColumnSpec("discharge_disposition", "VARCHAR", "Post-encounter disposition", sample_values=("HOME", "SNF", "REHAB", "AMA")),
        ),
    ),
    TableSpec(
        name="conditions",
        domain="Core Clinical",
        description="ICD-10-CM clinical diagnoses, chronic disease problem lists, and diagnostic onset timelines.",
        aliases=("condition", "conditions", "diagnosis", "diagnoses", "disease", "diseases", "icd10", "comorbidity"),
        columns=(
            ColumnSpec("condition_id", "VARCHAR", "Unique diagnostic condition record identifier", is_pk=True),
            ColumnSpec("patient_id", "VARCHAR", "Foreign key referencing patients.patient_id"),
            ColumnSpec("encounter_id", "VARCHAR", "Originating encounter referencing encounters.encounter_id"),
            ColumnSpec("condition_code", "VARCHAR", "ICD-10-CM diagnosis code", sample_values=("E11.9", "I10", "J45.909", "I50.9", "N18.3", "E78.5")),
            ColumnSpec("description", "VARCHAR", "Standardized clinical diagnosis description"),
            ColumnSpec("clinical_status", "VARCHAR", "Active or resolved status", sample_values=("ACTIVE", "RESOLVED", "REMISSION")),
            ColumnSpec("onset_date", "DATE", "Date condition was first clinically documented"),
            ColumnSpec("resolved_date", "DATE", "Date condition resolved if applicable"),
        ),
    ),
    TableSpec(
        name="observations",
        domain="Core Clinical",
        description="LOINC-coded vital signs, laboratory results, blood pressure readings, and quantitative clinical measurements.",
        aliases=("observation", "observations", "vital", "vitals", "lab", "labs", "measurement", "measurements", "reading", "loinc"),
        columns=(
            ColumnSpec("observation_id", "VARCHAR", "Unique clinical observation identifier", is_pk=True),
            ColumnSpec("patient_id", "VARCHAR", "Foreign key referencing patients.patient_id"),
            ColumnSpec("encounter_id", "VARCHAR", "Encounter context referencing encounters.encounter_id"),
            ColumnSpec("observation_code", "VARCHAR", "LOINC clinical measurement code", sample_values=("8480-6", "8462-4", "4548-4", "29463-7", "8867-4")),
            ColumnSpec("description", "VARCHAR", "Human-readable LOINC measurement name"),
            ColumnSpec("observation_value", "DOUBLE", "Numeric measurement value"),
            ColumnSpec("units", "VARCHAR", "UCUM unit of measure", sample_values=("mmHg", "%", "kg", "/min")),
            ColumnSpec("observation_date", "DATE", "Date observation specimen or vital sign was captured"),
        ),
    ),
    TableSpec(
        name="claims",
        domain="Revenue Cycle",
        description="Adjudicated institutional and professional insurance claims with billed, paid, copay, and denial statuses.",
        aliases=("claim", "claims", "billing", "billed", "reimbursement", "adjudication", "remittance"),
        columns=(
            ColumnSpec("claim_id", "VARCHAR", "Unique insurance claim identifier", is_pk=True),
            ColumnSpec("patient_id", "VARCHAR", "Beneficiary referencing patients.patient_id"),
            ColumnSpec("encounter_id", "VARCHAR", "Billed encounter referencing encounters.encounter_id"),
            ColumnSpec("payer_id", "VARCHAR", "Adjudicating payer referencing payers.payer_id"),
            ColumnSpec("total_billed", "DOUBLE", "Gross charges submitted on claim in USD"),
            ColumnSpec("total_paid", "DOUBLE", "Net amount paid by insurer in USD"),
            ColumnSpec("patient_copay", "DOUBLE", "Patient out-of-pocket copayment/coinsurance in USD"),
            ColumnSpec("claim_status", "VARCHAR", "Adjudication status", sample_values=("PAID", "DENIED", "PENDING")),
            ColumnSpec("service_date", "DATE", "Primary claim date of service"),
        ),
    ),
    TableSpec(
        name="medications",
        domain="Pharmacy",
        description="Outpatient prescriptions and inpatient medication administrations coded in RxNorm with dispense costs.",
        aliases=("medication", "medications", "prescription", "prescriptions", "drug", "drugs", "rx", "pharmacy", "rxnorm"),
        columns=(
            ColumnSpec("medication_id", "VARCHAR", "Unique medication order identifier", is_pk=True),
            ColumnSpec("patient_id", "VARCHAR", "Patient referencing patients.patient_id"),
            ColumnSpec("encounter_id", "VARCHAR", "Prescribing encounter referencing encounters.encounter_id"),
            ColumnSpec("payer_id", "VARCHAR", "Pharmacy benefit payer referencing payers.payer_id"),
            ColumnSpec("rxnorm_code", "VARCHAR", "RxNorm clinical drug code", sample_values=("860975", "314076", "745679", "197361", "200801")),
            ColumnSpec("medication_description", "VARCHAR", "Generic drug name, strength, and dose form"),
            ColumnSpec("medication_cost", "DOUBLE", "Total ingredient and dispensing cost in USD"),
            ColumnSpec("dispenses", "INTEGER", "Number of prescription refills/dispenses"),
            ColumnSpec("start_date", "DATE", "Prescription start date"),
            ColumnSpec("stop_date", "DATE", "Prescription discontinuation date"),
        ),
    ),
    TableSpec(
        name="procedures",
        domain="Core Clinical",
        description="SNOMED-CT and CPT coded surgical, diagnostic, and therapeutic clinical procedures performed during encounters.",
        aliases=("procedure", "procedures", "surgery", "surgeries", "surgical", "operation", "intervention", "cpt"),
        columns=(
            ColumnSpec("procedure_id", "VARCHAR", "Unique clinical procedure identifier", is_pk=True),
            ColumnSpec("patient_id", "VARCHAR", "Patient referencing patients.patient_id"),
            ColumnSpec("encounter_id", "VARCHAR", "Encounter referencing encounters.encounter_id"),
            ColumnSpec("provider_id", "VARCHAR", "Performing clinician referencing providers.provider_id"),
            ColumnSpec("procedure_code", "VARCHAR", "SNOMED-CT / CPT procedure code", sample_values=("430193006", "168731009", "252416005", "73761001")),
            ColumnSpec("procedure_description", "VARCHAR", "Standardized clinical procedure title"),
            ColumnSpec("procedure_cost", "DOUBLE", "Allowed procedural fee in USD"),
            ColumnSpec("performed_date", "DATE", "Date procedure was performed"),
        ),
    ),
    TableSpec(
        name="mart_readmission_30d",
        domain="Quality Analytics Mart",
        description="CMS Hospital Readmissions Reduction Program (HRRP) 30-day all-cause unplanned readmission tracking mart.",
        aliases=("readmission", "readmissions", "readmit", "readmitted", "30-day readmission", "hrrp", "mart_readmission_30d"),
        columns=(
            ColumnSpec("patient_id", "VARCHAR", "Patient referencing patients.patient_id"),
            ColumnSpec("index_encounter_id", "VARCHAR", "Initial discharge encounter referencing encounters.encounter_id", is_pk=True),
            ColumnSpec("readmit_encounter_id", "VARCHAR", "Subsequent readmission encounter ID within 30 days if readmitted"),
            ColumnSpec("days_to_readmission", "INTEGER", "Elapsed days between index discharge and subsequent admission"),
            ColumnSpec("is_30day_readmission", "INTEGER", "Binary indicator (1 = 30-day readmission occurred, 0 = none)", sample_values=("0", "1")),
            ColumnSpec("readmission_penalty_flag", "VARCHAR", "CMS HRRP penalty cohort eligibility", sample_values=("ELIGIBLE", "EXEMPT")),
        ),
    ),
    TableSpec(
        name="mart_pmpm_cost",
        domain="Actuarial Analytics Mart",
        description="Actuarial Per-Member-Per-Month (PMPM) longitudinal medical and pharmacy expenditure mart.",
        aliases=("pmpm", "member_month", "member month", "actuarial", "monthly spend", "mart_pmpm_cost", "capitated"),
        columns=(
            ColumnSpec("patient_id", "VARCHAR", "Attributed member referencing patients.patient_id"),
            ColumnSpec("payer_id", "VARCHAR", "Attributed health plan referencing payers.payer_id"),
            ColumnSpec("member_month", "VARCHAR", "Calendar year-month in YYYY-MM format", sample_values=("2023-12", "2024-01", "2024-02", "2024-03")),
            ColumnSpec("medical_spend", "DOUBLE", "Monthly institutional and outpatient medical spend in USD"),
            ColumnSpec("pharmacy_spend", "DOUBLE", "Monthly outpatient pharmacy spend in USD"),
            ColumnSpec("pmpm_cost", "DOUBLE", "Combined total Per-Member-Per-Month allowed cost in USD"),
        ),
    ),
    # --- 15 Enterprise Hospital Warehouse Dimension & Operational Tables ---
    TableSpec(
        name="providers",
        domain="Provider Network",
        description="Credentialed physicians, nurse practitioners, and specialists practicing across CareLake facilities.",
        aliases=("provider", "providers", "doctor", "doctors", "physician", "clinician", "attending", "npi"),
        columns=(
            ColumnSpec("provider_id", "VARCHAR", "Unique clinician identifier", is_pk=True),
            ColumnSpec("organization_id", "VARCHAR", "Primary hospital affiliation referencing organizations.organization_id"),
            ColumnSpec("provider_name", "VARCHAR", "Full clinician name and credentials"),
            ColumnSpec("npi_number", "VARCHAR", "10-digit National Provider Identifier"),
            ColumnSpec("specialty", "VARCHAR", "Board-certified specialty", sample_values=("INTERNAL_MEDICINE", "CARDIOLOGY", "EMERGENCY_MEDICINE", "ENDOCRINOLOGY")),
            ColumnSpec("department", "VARCHAR", "Hospital clinical department"),
            ColumnSpec("active_flag", "BOOLEAN", "Active medical staff credentialing flag"),
            ColumnSpec("hire_date", "DATE", "Initial medical staff appointment date"),
        ),
    ),
    TableSpec(
        name="organizations",
        domain="Facility Network",
        description="Hospitals, ambulatory surgery centers, and urgent care clinics in the CareLake delivery system.",
        aliases=("organization", "organizations", "facility", "facilities", "hospital", "clinic", "site"),
        columns=(
            ColumnSpec("organization_id", "VARCHAR", "Unique healthcare facility identifier", is_pk=True),
            ColumnSpec("organization_name", "VARCHAR", "Legal hospital or clinic name"),
            ColumnSpec("facility_type", "VARCHAR", "Facility classification", sample_values=("ACADEMIC_MEDICAL_CENTER", "COMMUNITY_HOSPITAL", "OUTPATIENT_CLINIC")),
            ColumnSpec("city", "VARCHAR", "Facility municipality"),
            ColumnSpec("state", "VARCHAR", "2-letter US state code"),
            ColumnSpec("zip_code", "VARCHAR", "Facility 5-digit ZIP code"),
            ColumnSpec("bed_capacity", "INTEGER", "Licensed inpatient bed count"),
            ColumnSpec("trauma_level", "VARCHAR", "ACS trauma center designation", sample_values=("LEVEL_I", "LEVEL_II", "NON_TRAUMA")),
        ),
    ),
    TableSpec(
        name="payers",
        domain="Revenue Cycle",
        description="Commercial insurers, Medicare, and Medicaid managed care organizations contracting with CareLake.",
        aliases=("payer", "payers", "insurer", "insurance plan", "health plan", "carrier"),
        columns=(
            ColumnSpec("payer_id", "VARCHAR", "Unique insurance payer identifier", is_pk=True),
            ColumnSpec("payer_name", "VARCHAR", "Health plan or government program name", sample_values=("Medicare", "BlueCross", "Medicaid", "UnitedHealth")),
            ColumnSpec("plan_type", "VARCHAR", "Product line type", sample_values=("MEDICARE", "MEDICAID", "PPO", "HMO")),
            ColumnSpec("ownership_type", "VARCHAR", "Government or commercial ownership", sample_values=("GOVERNMENT", "COMMERCIAL")),
            ColumnSpec("reimbursement_tier", "VARCHAR", "Contracted fee schedule tier", sample_values=("TIER_1", "TIER_2", "CAPITATED")),
            ColumnSpec("headquarters_state", "VARCHAR", "Domicile state code"),
            ColumnSpec("contract_effective_date", "DATE", "Current payer contract start date"),
            ColumnSpec("active_members", "INTEGER", "Enrolled CareLake attributed lives"),
        ),
    ),
    TableSpec(
        name="allergies",
        domain="Clinical Safety",
        description="Documented drug, food, and environmental patient allergies and adverse reaction severities.",
        aliases=("allergy", "allergies", "allergen", "anaphylaxis", "hypersensitivity"),
        columns=(
            ColumnSpec("allergy_id", "VARCHAR", "Unique allergy record identifier", is_pk=True),
            ColumnSpec("patient_id", "VARCHAR", "Patient referencing patients.patient_id"),
            ColumnSpec("encounter_id", "VARCHAR", "Documenting encounter referencing encounters.encounter_id"),
            ColumnSpec("allergen_code", "VARCHAR", "SNOMED/RxNorm allergen code"),
            ColumnSpec("allergen_description", "VARCHAR", "Substance name (e.g., Penicillin, Latex, Peanuts)"),
            ColumnSpec("reaction_severity", "VARCHAR", "Clinical reaction severity", sample_values=("MILD", "MODERATE", "SEVERE")),
            ColumnSpec("category", "VARCHAR", "Allergen class", sample_values=("MEDICATION", "FOOD", "ENVIRONMENT")),
            ColumnSpec("recorded_date", "DATE", "Date allergy was verified"),
        ),
    ),
    TableSpec(
        name="immunizations",
        domain="Preventive Care",
        description="CVX-coded vaccine administrations, booster series tracking, and preventive immunization records.",
        aliases=("immunization", "immunizations", "vaccine", "vaccines", "vaccination", "cvx"),
        columns=(
            ColumnSpec("immunization_id", "VARCHAR", "Unique vaccine administration identifier", is_pk=True),
            ColumnSpec("patient_id", "VARCHAR", "Patient referencing patients.patient_id"),
            ColumnSpec("encounter_id", "VARCHAR", "Encounter referencing encounters.encounter_id"),
            ColumnSpec("cvx_code", "VARCHAR", "CDC CVX vaccine code", sample_values=("140", "208", "033")),
            ColumnSpec("vaccine_name", "VARCHAR", "Standardized vaccine product description"),
            ColumnSpec("dose_number", "INTEGER", "Dose sequence number in immunization series"),
            ColumnSpec("administration_cost", "DOUBLE", "Vaccine product and administration fee in USD"),
            ColumnSpec("administered_date", "DATE", "Date vaccine was administered"),
        ),
    ),
    TableSpec(
        name="careplans",
        domain="Care Management",
        description="Multidisciplinary longitudinal care management plans for chronic disease and post-discharge protocols.",
        aliases=("careplan", "careplans", "care plan", "treatment plan", "disease management"),
        columns=(
            ColumnSpec("careplan_id", "VARCHAR", "Unique longitudinal care plan identifier", is_pk=True),
            ColumnSpec("patient_id", "VARCHAR", "Patient referencing patients.patient_id"),
            ColumnSpec("encounter_id", "VARCHAR", "Initiating encounter referencing encounters.encounter_id"),
            ColumnSpec("careplan_code", "VARCHAR", "SNOMED-CT care plan protocol code"),
            ColumnSpec("careplan_description", "VARCHAR", "Care management program title"),
            ColumnSpec("reason_code", "VARCHAR", "Target diagnosis ICD-10 code"),
            ColumnSpec("plan_status", "VARCHAR", "Lifecycle status", sample_values=("ACTIVE", "COMPLETED", "REVOKED")),
            ColumnSpec("start_date", "DATE", "Care plan enrollment date"),
            ColumnSpec("target_end_date", "DATE", "Scheduled care plan review or completion date"),
        ),
    ),
    TableSpec(
        name="imaging_studies",
        domain="Diagnostic Radiology",
        description="DICOM radiology imaging studies across CT, MRI, X-Ray, and Ultrasound modalities.",
        aliases=("imaging", "imaging_studies", "radiology", "xray", "mri", "ct scan", "dicom"),
        columns=(
            ColumnSpec("imaging_id", "VARCHAR", "Unique radiology study identifier", is_pk=True),
            ColumnSpec("patient_id", "VARCHAR", "Patient referencing patients.patient_id"),
            ColumnSpec("encounter_id", "VARCHAR", "Ordering encounter referencing encounters.encounter_id"),
            ColumnSpec("modality_code", "VARCHAR", "DICOM imaging modality", sample_values=("CT", "MR", "DX", "US")),
            ColumnSpec("body_site_code", "VARCHAR", "SNOMED anatomical site code"),
            ColumnSpec("body_site_description", "VARCHAR", "Target anatomical region"),
            ColumnSpec("sop_class", "VARCHAR", "DICOM SOP Class UID"),
            ColumnSpec("study_cost", "DOUBLE", "Technical and professional radiology charge in USD"),
            ColumnSpec("study_timestamp", "TIMESTAMP", "Image acquisition timestamp"),
        ),
    ),
    TableSpec(
        name="devices",
        domain="Clinical Implants",
        description="FDA UDI-tracked implantable medical devices, pacemakers, insulin pumps, and prosthetics.",
        aliases=("device", "devices", "implant", "implants", "pacemaker", "udi"),
        columns=(
            ColumnSpec("device_id", "VARCHAR", "Unique medical device record identifier", is_pk=True),
            ColumnSpec("patient_id", "VARCHAR", "Patient referencing patients.patient_id"),
            ColumnSpec("encounter_id", "VARCHAR", "Implanting encounter referencing encounters.encounter_id"),
            ColumnSpec("udi_carrier", "VARCHAR", "FDA Unique Device Identifier barcode string"),
            ColumnSpec("device_code", "VARCHAR", "SNOMED-CT device type code"),
            ColumnSpec("device_description", "VARCHAR", "Device model and clinical category"),
            ColumnSpec("implant_date", "DATE", "Date device was implanted or issued"),
            ColumnSpec("removal_date", "DATE", "Date device was explanted if applicable"),
        ),
    ),
    TableSpec(
        name="supplies",
        domain="Hospital Supply Chain",
        description="Consumable surgical supplies, wound dressings, catheters, and point-of-care medical inventory used per encounter.",
        aliases=("supply", "supplies", "consumables", "medical supply"),
        columns=(
            ColumnSpec("supply_id", "VARCHAR", "Unique supply consumption record identifier", is_pk=True),
            ColumnSpec("patient_id", "VARCHAR", "Patient referencing patients.patient_id"),
            ColumnSpec("encounter_id", "VARCHAR", "Encounter referencing encounters.encounter_id"),
            ColumnSpec("supply_code", "VARCHAR", "HCPCS / SNOMED supply item code"),
            ColumnSpec("supply_description", "VARCHAR", "Supply item description"),
            ColumnSpec("quantity_used", "INTEGER", "Units dispensed during encounter"),
            ColumnSpec("unit_cost", "DOUBLE", "Unit acquisition cost in USD"),
            ColumnSpec("supplied_date", "DATE", "Date supply item was billed"),
        ),
    ),
    TableSpec(
        name="payer_transitions",
        domain="Revenue Cycle",
        description="Longitudinal member insurance enrollment spans, cobranded secondary coverage, and plan transitions.",
        aliases=("payer_transitions", "enrollment history", "coverage span", "plan transition"),
        columns=(
            ColumnSpec("transition_id", "VARCHAR", "Unique enrollment span identifier", is_pk=True),
            ColumnSpec("patient_id", "VARCHAR", "Member referencing patients.patient_id"),
            ColumnSpec("payer_id", "VARCHAR", "Primary payer referencing payers.payer_id"),
            ColumnSpec("secondary_payer_id", "VARCHAR", "Coordination-of-benefits secondary payer ID"),
            ColumnSpec("plan_ownership", "VARCHAR", "Policyholder relationship", sample_values=("SELF", "SPOUSE", "DEPENDENT")),
            ColumnSpec("coverage_start_date", "DATE", "Effective start date of coverage period"),
            ColumnSpec("coverage_end_date", "DATE", "Termination date of coverage period"),
            ColumnSpec("premium_amount", "DOUBLE", "Annualized policy premium in USD"),
        ),
    ),
    TableSpec(
        name="clinical_notes",
        domain="EHR Documentation",
        description="Metadata index of signed progress notes, discharge summaries, and specialist consult documentation.",
        aliases=("clinical_notes", "progress note", "discharge summary", "ehr note"),
        columns=(
            ColumnSpec("note_id", "VARCHAR", "Unique clinical document identifier", is_pk=True),
            ColumnSpec("patient_id", "VARCHAR", "Patient referencing patients.patient_id"),
            ColumnSpec("encounter_id", "VARCHAR", "Encounter referencing encounters.encounter_id"),
            ColumnSpec("author_provider_id", "VARCHAR", "Signing clinician referencing providers.provider_id"),
            ColumnSpec("note_type", "VARCHAR", "Document type", sample_values=("DISCHARGE_SUMMARY", "PROGRESS_NOTE", "ED_TRIAGE", "CONSULT")),
            ColumnSpec("clinical_service", "VARCHAR", "Authoring hospital service line"),
            ColumnSpec("word_count", "INTEGER", "Token/word length of clinical narrative"),
            ColumnSpec("signed_timestamp", "TIMESTAMP", "Electronic signature attestation timestamp"),
        ),
    ),
    TableSpec(
        name="lab_orders",
        domain="Laboratory LIS",
        description="CPOE laboratory test requisitions, STAT priority flags, specimen turnaround tracking, and LOINC panels.",
        aliases=("lab_orders", "lab order", "requisition", "cpoe lab"),
        columns=(
            ColumnSpec("lab_order_id", "VARCHAR", "Unique laboratory requisition identifier", is_pk=True),
            ColumnSpec("patient_id", "VARCHAR", "Patient referencing patients.patient_id"),
            ColumnSpec("encounter_id", "VARCHAR", "Encounter referencing encounters.encounter_id"),
            ColumnSpec("ordering_provider_id", "VARCHAR", "Ordering clinician referencing providers.provider_id"),
            ColumnSpec("panel_loinc_code", "VARCHAR", "Orderable LOINC panel code", sample_values=("24323-8", "58410-2", "4548-4")),
            ColumnSpec("panel_name", "VARCHAR", "Laboratory panel name (e.g., Comprehensive Metabolic Panel)"),
            ColumnSpec("priority_level", "VARCHAR", "Order urgency", sample_values=("ROUTINE", "STAT", "TIMED")),
            ColumnSpec("order_status", "VARCHAR", "Fulfillment status", sample_values=("COMPLETED", "COLLECTED", "CANCELLED")),
            ColumnSpec("ordered_timestamp", "TIMESTAMP", "CPOE order entry timestamp"),
        ),
    ),
    TableSpec(
        name="bed_assignments",
        domain="Hospital Operations",
        description="Inpatient ADT bed transfers, ICU acuity tracking, ward occupancy, and room assignment timestamps.",
        aliases=("bed_assignments", "bed", "icu bed", "ward", "room assignment", "adt"),
        columns=(
            ColumnSpec("assignment_id", "VARCHAR", "Unique ADT bed assignment identifier", is_pk=True),
            ColumnSpec("encounter_id", "VARCHAR", "Inpatient encounter referencing encounters.encounter_id"),
            ColumnSpec("organization_id", "VARCHAR", "Hospital facility referencing organizations.organization_id"),
            ColumnSpec("ward_code", "VARCHAR", "Nursing unit code", sample_values=("ICU-A", "MED-SURG-3", "CARD-STEP", "ED-OBS")),
            ColumnSpec("room_number", "VARCHAR", "Physical hospital room identifier"),
            ColumnSpec("bed_label", "VARCHAR", "Bed bay designation"),
            ColumnSpec("acuity_level", "VARCHAR", "Nursing acuity classification", sample_values=("CRITICAL", "ACUTE", "TELEMETRY")),
            ColumnSpec("assigned_start", "TIMESTAMP", "Bed occupancy start timestamp"),
            ColumnSpec("assigned_end", "TIMESTAMP", "Bed release or transfer timestamp"),
        ),
    ),
    TableSpec(
        name="department_budgets",
        domain="Hospital Finance",
        description="Quarterly hospital cost-center budgets, actual operating expenditures, and financial variance ledger.",
        aliases=("department_budgets", "budget", "cost center", "operating variance", "fiscal"),
        columns=(
            ColumnSpec("budget_id", "VARCHAR", "Unique departmental budget ledger ID", is_pk=True),
            ColumnSpec("organization_id", "VARCHAR", "Hospital facility referencing organizations.organization_id"),
            ColumnSpec("department_name", "VARCHAR", "Clinical or administrative department"),
            ColumnSpec("fiscal_year", "INTEGER", "4-digit hospital fiscal year"),
            ColumnSpec("fiscal_quarter", "VARCHAR", "Fiscal quarter", sample_values=("Q1", "Q2", "Q3", "Q4")),
            ColumnSpec("allocated_budget", "DOUBLE", "Approved quarterly operating budget in USD"),
            ColumnSpec("actual_expenditure", "DOUBLE", "Recognized quarterly departmental spend in USD"),
            ColumnSpec("variance_amount", "DOUBLE", "Budget minus actual expenditure variance in USD"),
        ),
    ),
    TableSpec(
        name="audit_events",
        domain="HIPAA Governance",
        description="Immutable HIPAA security audit log capturing EHR record access, actor clinicians, and break-glass justifications.",
        aliases=("audit_events", "audit log", "hipaa log", "access log", "security event"),
        columns=(
            ColumnSpec("audit_id", "VARCHAR", "Unique security audit event identifier", is_pk=True),
            ColumnSpec("actor_provider_id", "VARCHAR", "Accessing user referencing providers.provider_id"),
            ColumnSpec("patient_id", "VARCHAR", "Accessed chart referencing patients.patient_id"),
            ColumnSpec("resource_table", "VARCHAR", "Target clinical resource table accessed"),
            ColumnSpec("action_type", "VARCHAR", "CRUD audit action", sample_values=("READ", "EXPORT", "AMEND")),
            ColumnSpec("access_reason", "VARCHAR", "HIPAA treatment/payment/operations justification"),
            ColumnSpec("source_ip", "VARCHAR", "Workstation IPv4 address"),
            ColumnSpec("event_timestamp", "TIMESTAMP", "UTC audit event timestamp"),
        ),
    ),
)

CARELAKE_TABLE_MAP: dict[str, TableSpec] = {t.name: t for t in CARELAKE_TABLES}


# ---------------------------------------------------------------------------
# 2. Foreign-Key Join Graph Edges
# ---------------------------------------------------------------------------

CARELAKE_FOREIGN_KEYS: tuple[ForeignKeySpec, ...] = (
    # Core patient-centric links (weight 1.0 so patient hub acts as natural Steiner bridge)
    ForeignKeySpec("encounters", "patient_id", "patients", "patient_id", weight=1.0),
    ForeignKeySpec("conditions", "patient_id", "patients", "patient_id", weight=1.0),
    ForeignKeySpec("observations", "patient_id", "patients", "patient_id", weight=1.0),
    ForeignKeySpec("claims", "patient_id", "patients", "patient_id", weight=1.0),
    ForeignKeySpec("medications", "patient_id", "patients", "patient_id", weight=1.0),
    ForeignKeySpec("procedures", "patient_id", "patients", "patient_id", weight=1.0),
    ForeignKeySpec("mart_readmission_30d", "patient_id", "patients", "patient_id", weight=1.0),
    ForeignKeySpec("mart_pmpm_cost", "patient_id", "patients", "patient_id", weight=1.0),
    # Encounter-level clinical & billing links (secondaryencounter FK weight 2.5 > 2.0 so patient-level longitudinal joins bridge cleanly via `patients`, while encounter-bound tables like `procedures` and `mart_readmission_30d` join directly on `encounter_id`)
    ForeignKeySpec("conditions", "encounter_id", "encounters", "encounter_id", weight=2.5),
    ForeignKeySpec("observations", "encounter_id", "encounters", "encounter_id", weight=2.5),
    ForeignKeySpec("claims", "encounter_id", "encounters", "encounter_id", weight=2.5),
    ForeignKeySpec("medications", "encounter_id", "encounters", "encounter_id", weight=2.5),
    ForeignKeySpec("procedures", "encounter_id", "encounters", "encounter_id", weight=1.0),
    ForeignKeySpec("mart_readmission_30d", "index_encounter_id", "encounters", "encounter_id", weight=1.0),
    # Provider, Organization & Payer network links
    ForeignKeySpec("patients", "primary_payer_id", "payers", "payer_id", weight=1.2),
    ForeignKeySpec("encounters", "provider_id", "providers", "provider_id", weight=1.1),
    ForeignKeySpec("encounters", "organization_id", "organizations", "organization_id", weight=1.1),
    ForeignKeySpec("encounters", "payer_id", "payers", "payer_id", weight=1.2),
    ForeignKeySpec("claims", "payer_id", "payers", "payer_id", weight=1.1),
    ForeignKeySpec("medications", "payer_id", "payers", "payer_id", weight=1.2),
    ForeignKeySpec("procedures", "provider_id", "providers", "provider_id", weight=1.2),
    ForeignKeySpec("mart_pmpm_cost", "payer_id", "payers", "payer_id", weight=1.2),
    ForeignKeySpec("providers", "organization_id", "organizations", "organization_id", weight=1.1),
    # Enterprise operational & specialty clinical table links
    ForeignKeySpec("allergies", "patient_id", "patients", "patient_id", weight=1.0),
    ForeignKeySpec("allergies", "encounter_id", "encounters", "encounter_id", weight=1.4),
    ForeignKeySpec("immunizations", "patient_id", "patients", "patient_id", weight=1.0),
    ForeignKeySpec("immunizations", "encounter_id", "encounters", "encounter_id", weight=1.4),
    ForeignKeySpec("careplans", "patient_id", "patients", "patient_id", weight=1.0),
    ForeignKeySpec("careplans", "encounter_id", "encounters", "encounter_id", weight=1.4),
    ForeignKeySpec("imaging_studies", "patient_id", "patients", "patient_id", weight=1.0),
    ForeignKeySpec("imaging_studies", "encounter_id", "encounters", "encounter_id", weight=1.2),
    ForeignKeySpec("devices", "patient_id", "patients", "patient_id", weight=1.0),
    ForeignKeySpec("devices", "encounter_id", "encounters", "encounter_id", weight=1.2),
    ForeignKeySpec("supplies", "patient_id", "patients", "patient_id", weight=1.0),
    ForeignKeySpec("supplies", "encounter_id", "encounters", "encounter_id", weight=1.2),
    ForeignKeySpec("payer_transitions", "patient_id", "patients", "patient_id", weight=1.0),
    ForeignKeySpec("payer_transitions", "payer_id", "payers", "payer_id", weight=1.1),
    ForeignKeySpec("clinical_notes", "patient_id", "patients", "patient_id", weight=1.0),
    ForeignKeySpec("clinical_notes", "encounter_id", "encounters", "encounter_id", weight=1.1),
    ForeignKeySpec("clinical_notes", "author_provider_id", "providers", "provider_id", weight=1.2),
    ForeignKeySpec("lab_orders", "patient_id", "patients", "patient_id", weight=1.0),
    ForeignKeySpec("lab_orders", "encounter_id", "encounters", "encounter_id", weight=1.1),
    ForeignKeySpec("lab_orders", "ordering_provider_id", "providers", "provider_id", weight=1.2),
    ForeignKeySpec("bed_assignments", "encounter_id", "encounters", "encounter_id", weight=1.0),
    ForeignKeySpec("bed_assignments", "organization_id", "organizations", "organization_id", weight=1.2),
    ForeignKeySpec("department_budgets", "organization_id", "organizations", "organization_id", weight=1.0),
    ForeignKeySpec("audit_events", "actor_provider_id", "providers", "provider_id", weight=1.1),
    ForeignKeySpec("audit_events", "patient_id", "patients", "patient_id", weight=1.1),
)


# ---------------------------------------------------------------------------
# 3. Canonical Categorical Domain Values & Colloquial Clinical Vocabulary
# ---------------------------------------------------------------------------

CARELAKE_DOMAIN_VALUES: tuple[DomainValueSpec, ...] = (
    # ICD-10 Conditions
    DomainValueSpec(
        "conditions",
        "condition_code",
        "E11.9",
        "Type 2 Diabetes Mellitus",
        ("type 2 diabetes", "diabetes", "diabetic", "sugar sickness", "t2dm", "diabetes mellitus", "e11.9"),
    ),
    DomainValueSpec(
        "conditions",
        "condition_code",
        "I10",
        "Essential Hypertension",
        ("hypertension", "essential hypertension", "high bp", "high blood pressure", "htn", "elevated bp", "i10"),
    ),
    DomainValueSpec(
        "conditions",
        "condition_code",
        "J45.909",
        "Unspecified Asthma",
        ("asthma", "bronchial asthma", "reactive airway", "wheezing disorder", "j45.909"),
    ),
    DomainValueSpec(
        "conditions",
        "condition_code",
        "I50.9",
        "Heart Failure",
        ("heart failure", "congestive heart failure", "chf", "cardiac failure", "i50.9"),
    ),
    DomainValueSpec(
        "conditions",
        "condition_code",
        "N18.3",
        "Chronic Kidney Disease Stage 3",
        ("chronic kidney disease", "ckd", "renal disease", "kidney failure", "stage 3 ckd", "n18.3"),
    ),
    DomainValueSpec(
        "conditions",
        "condition_code",
        "E78.5",
        "Hyperlipidemia",
        ("hyperlipidemia", "high cholesterol", "dyslipidemia", "elevated lipids", "e78.5"),
    ),
    # LOINC Clinical Observations
    DomainValueSpec(
        "observations",
        "observation_code",
        "8480-6",
        "Systolic Blood Pressure",
        ("systolic blood pressure", "systolic bp", "blood pressure", "sbp", "8480-6"),
    ),
    DomainValueSpec(
        "observations",
        "observation_code",
        "8462-4",
        "Diastolic Blood Pressure",
        ("diastolic blood pressure", "diastolic bp", "dbp", "8462-4"),
    ),
    DomainValueSpec(
        "observations",
        "observation_code",
        "4548-4",
        "Hemoglobin A1c",
        ("hba1c", "hemoglobin a1c", "a1c", "glycated hemoglobin", "4548-4"),
    ),
    DomainValueSpec(
        "observations",
        "observation_code",
        "29463-7",
        "Body Weight",
        ("body weight", "patient weight", "weight kg", "29463-7"),
    ),
    DomainValueSpec(
        "observations",
        "observation_code",
        "8867-4",
        "Heart Rate",
        ("heart rate", "pulse rate", "resting pulse", "8867-4"),
    ),
    # Encounter Classes
    DomainValueSpec(
        "encounters",
        "encounter_class",
        "INPATIENT",
        "Inpatient Hospital Admission",
        ("inpatient", "inpatient care", "inpatient stays", "inpatient encounters", "hospital admission", "hospitalized"),
    ),
    DomainValueSpec(
        "encounters",
        "encounter_class",
        "EMERGENCY",
        "Emergency Department Visit",
        ("emergency", "emergency admissions", "emergency visits", "emergency encounters", "er visit", "ed visit", "emergency room"),
    ),
    DomainValueSpec(
        "encounters",
        "encounter_class",
        "AMBULATORY",
        "Ambulatory Outpatient Visit",
        ("ambulatory", "ambulatory visits", "ambulatory encounters", "outpatient", "outpatient clinic"),
    ),
    DomainValueSpec(
        "encounters",
        "encounter_class",
        "URGENTCARE",
        "Urgent Care Visit",
        ("urgent care", "urgentcare", "walk-in urgent"),
    ),
    DomainValueSpec(
        "encounters",
        "encounter_class",
        "WELLNESS",
        "Preventive Wellness Visit",
        ("wellness", "wellness visit", "annual checkup", "preventive exam"),
    ),
    # Claim Adjudication Statuses
    DomainValueSpec(
        "claims",
        "claim_status",
        "PAID",
        "Paid Insurance Claim",
        ("paid claims", "paid insurance claims", "status paid", "reimbursed claims", "adjudicated paid"),
    ),
    DomainValueSpec(
        "claims",
        "claim_status",
        "DENIED",
        "Denied Insurance Claim",
        ("denied claims", "status denied", "rejected claims", "claim denial"),
    ),
    DomainValueSpec(
        "claims",
        "claim_status",
        "PENDING",
        "Pending Insurance Claim",
        ("pending claims", "status pending", "in review claims", "unadjudicated"),
    ),
    # Demographics
    DomainValueSpec(
        "patients",
        "gender",
        "F",
        "Female Patient",
        ("female", "female patients", "women"),
    ),
    DomainValueSpec(
        "patients",
        "gender",
        "M",
        "Male Patient",
        ("male", "male patients", "men"),
    ),
    DomainValueSpec(
        "patients",
        "race",
        "WHITE",
        "White Race Category",
        ("white patients", "race white", "caucasian"),
    ),
    DomainValueSpec(
        "patients",
        "race",
        "BLACK",
        "Black or African American",
        ("black patients", "african american"),
    ),
    DomainValueSpec(
        "patients",
        "race",
        "ASIAN",
        "Asian Race Category",
        ("asian patients", "race asian"),
    ),
    DomainValueSpec(
        "patients",
        "race",
        "HISPANIC",
        "Hispanic Category",
        ("hispanic patients", "latino patients"),
    ),
    # Observation Units
    DomainValueSpec(
        "observations",
        "units",
        "mmHg",
        "Millimeters of Mercury",
        ("unit mmhg", "mmhg"),
    ),
    # 30-day Readmission Flag
    DomainValueSpec(
        "mart_readmission_30d",
        "is_30day_readmission",
        "1",
        "30-Day Readmission Positive",
        ("30-day readmission", "30-day readmissions", "readmitted within 30 days", "readmitted patients"),
    ),
)


def get_schema_dict() -> dict[str, list[str]]:
    """Return `{table_name: [col1, col2, ...]}` for all 24 CareLake tables."""
    return {t.name: t.column_names for t in CARELAKE_TABLES}


def count_prompt_tokens(text: str) -> int:
    """Deterministic subword + SQL punctuation tokenizer matching BPE granularity."""
    return len(re.findall(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]", text))


# ---------------------------------------------------------------------------
# 4. Deterministic, Idempotent Synthetic Warehouse Seeder (~230+ Rows)
# ---------------------------------------------------------------------------

def seed_carelake_duckdb(con: duckdb.DuckDBPyConnection) -> None:
    """
    Create all 24 CareLake enterprise tables and deterministically populate ~230+
    longitudinal clinical, billing, pharmacy, procedural, and operational records.
    Idempotent: safe to invoke repeatedly on the same DuckDB connection.
    """
    for table in CARELAKE_TABLES:
        cols_ddl = ", ".join(f"{c.name} {c.dtype}" for c in table.columns)
        con.execute(f"CREATE TABLE IF NOT EXISTS {table.name} ({cols_ddl});")

    existing_count = con.execute("SELECT count(*) FROM patients").fetchone()
    if existing_count and existing_count[0] > 0:
        return

    # 1. Organizations (4 facilities)
    organizations_rows = [
        ("org-1", "CareLake Academic Medical Center", "ACADEMIC_MEDICAL_CENTER", "Cambridge", "MA", "02138", 680, "LEVEL_I"),
        ("org-2", "Beacon Metro Community Hospital", "COMMUNITY_HOSPITAL", "Boston", "MA", "02115", 310, "LEVEL_II"),
        ("org-3", "Hudson Valley Care Pavilion", "COMMUNITY_HOSPITAL", "New York", "NY", "10001", 420, "LEVEL_I"),
        ("org-4", "Bayview Ambulatory Specialty Clinic", "OUTPATIENT_CLINIC", "San Francisco", "CA", "94107", 45, "NON_TRAUMA"),
    ]
    con.executemany("INSERT INTO organizations VALUES (?, ?, ?, ?, ?, ?, ?, ?)", organizations_rows)

    # 2. Payers (4 payers)
    payers_rows = [
        ("pay-1", "Medicare", "MEDICARE", "GOVERNMENT", "TIER_1", "MD", "2020-01-01", 48500),
        ("pay-2", "BlueCross Massachusetts", "PPO", "COMMERCIAL", "TIER_1", "MA", "2021-01-01", 62300),
        ("pay-3", "MassHealth Medicaid", "MEDICAID", "GOVERNMENT", "CAPITATED", "MA", "2019-07-01", 39100),
        ("pay-4", "UnitedHealth Commercial", "HMO", "COMMERCIAL", "TIER_2", "MN", "2022-01-01", 51400),
    ]
    con.executemany("INSERT INTO payers VALUES (?, ?, ?, ?, ?, ?, ?, ?)", payers_rows)

    # 3. Providers (8 clinicians)
    providers_rows = [
        ("prov-1", "org-1", "Dr. Elena Rostova MD", "1093847561", "INTERNAL_MEDICINE", "Internal Medicine", True, "2015-06-15"),
        ("prov-2", "org-1", "Dr. Marcus Vance MD", "1284950672", "CARDIOLOGY", "Cardiology", True, "2017-09-01"),
        ("prov-3", "org-1", "Dr. Priya Nair MD", "1375061783", "EMERGENCY_MEDICINE", "Emergency Medicine", True, "2019-03-11"),
        ("prov-4", "org-2", "Dr. Samuel Chen MD", "1466172894", "ENDOCRINOLOGY", "Endocrinology", True, "2016-11-20"),
        ("prov-5", "org-2", "Dr. Hannah Brooks NP", "1557283905", "INTERNAL_MEDICINE", "Primary Care", True, "2020-08-03"),
        ("prov-6", "org-3", "Dr. David Morales MD", "1648394016", "PULMONOLOGY", "Pulmonology", True, "2018-02-14"),
        ("prov-7", "org-3", "Dr. Rachel Kim MD", "1739405127", "NEPHROLOGY", "Nephrology", True, "2014-05-19"),
        ("prov-8", "org-4", "Dr. Owen Patel MD", "1820516238", "GENERAL_SURGERY", "Surgery", True, "2021-01-10"),
    ]
    con.executemany("INSERT INTO providers VALUES (?, ?, ?, ?, ?, ?, ?, ?)", providers_rows)

    # 4. Patients (20 patients: diverse demographics, birth years, zip codes)
    patients_rows = [
        ("p-1", "Alice", "Smith", "1980-01-01", "F", "WHITE", "NON_HISPANIC", "02138", "MA", "pay-2"),
        ("p-2", "Robert", "Johnson", "1958-04-12", "M", "WHITE", "NON_HISPANIC", "02138", "MA", "pay-1"),
        ("p-3", "Maria", "Garcia", "1974-09-23", "F", "HISPANIC", "HISPANIC", "02139", "MA", "pay-4"),
        ("p-4", "James", "Williams", "1965-11-05", "M", "BLACK", "NON_HISPANIC", "02115", "MA", "pay-1"),
        ("p-5", "Mei", "Lin", "1988-07-19", "F", "ASIAN", "NON_HISPANIC", "02138", "MA", "pay-2"),
        ("p-6", "David", "Smith", "1952-02-28", "M", "WHITE", "NON_HISPANIC", "10001", "NY", "pay-1"),
        ("p-7", "Fatima", "Hassan", "1993-06-14", "F", "OTHER", "NON_HISPANIC", "02115", "MA", "pay-3"),
        ("p-8", "Carlos", "Rodriguez", "1971-12-30", "M", "HISPANIC", "HISPANIC", "10001", "NY", "pay-4"),
        ("p-9", "Sarah", "Connor", "1984-03-08", "F", "WHITE", "NON_HISPANIC", "02138", "MA", "pay-2"),
        ("p-10", "Anthony", "Davis", "1960-08-17", "M", "BLACK", "NON_HISPANIC", "94107", "CA", "pay-1"),
        ("p-11", "Grace", "Park", "1979-05-25", "F", "ASIAN", "NON_HISPANIC", "94107", "CA", "pay-4"),
        ("p-12", "Thomas", "Miller", "1949-10-03", "M", "WHITE", "NON_HISPANIC", "02139", "MA", "pay-1"),
        ("p-13", "Elena", "Martinez", "1996-01-21", "F", "HISPANIC", "HISPANIC", "02138", "MA", "pay-3"),
        ("p-14", "Marcus", "Robinson", "1968-07-09", "M", "BLACK", "NON_HISPANIC", "02115", "MA", "pay-2"),
        ("p-15", "Chloe", "Anderson", "1982-11-16", "F", "WHITE", "NON_HISPANIC", "10001", "NY", "pay-2"),
        ("p-16", "Daniel", "Lee", "1976-04-02", "M", "ASIAN", "NON_HISPANIC", "02139", "MA", "pay-4"),
        ("p-17", "Olivia", "Taylor", "1955-12-11", "F", "WHITE", "NON_HISPANIC", "02138", "MA", "pay-1"),
        ("p-18", "Noah", "Jackson", "1991-08-29", "M", "BLACK", "NON_HISPANIC", "60611", "IL", "pay-3"),
        ("p-19", "Sophia", "White", "1986-02-07", "F", "WHITE", "NON_HISPANIC", "02115", "MA", "pay-2"),
        ("p-20", "Liam", "Harris", "1963-06-22", "M", "WHITE", "NON_HISPANIC", "10001", "NY", "pay-1"),
    ]
    con.executemany("INSERT INTO patients VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", patients_rows)

    # 5. Encounters (34 encounters across all 5 encounter classes; p-1 visits all 5 classes!)
    encounters_rows = [
        ("enc-1", "p-1", "prov-1", "org-1", "pay-2", "INPATIENT", 4500.0, 3600.0, 72.0, "2024-01-01 08:00:00", "2024-01-04 08:00:00", "HOME"),
        ("enc-2", "p-1", "prov-3", "org-1", "pay-2", "EMERGENCY", 1850.0, 1480.0, 9.5, "2024-01-18 19:00:00", "2024-01-19 04:30:00", "HOME"),
        ("enc-3", "p-1", "prov-1", "org-1", "pay-2", "INPATIENT", 6200.0, 4960.0, 96.0, "2024-01-22 10:00:00", "2024-01-26 10:00:00", "HOME"),
        ("enc-4", "p-1", "prov-4", "org-2", "pay-2", "AMBULATORY", 320.0, 256.0, 1.5, "2024-02-10 09:00:00", "2024-02-10 10:30:00", "HOME"),
        ("enc-5", "p-1", "prov-5", "org-2", "pay-2", "URGENTCARE", 480.0, 384.0, 2.5, "2024-03-04 14:00:00", "2024-03-04 16:30:00", "HOME"),
        ("enc-6", "p-1", "prov-5", "org-2", "pay-2", "WELLNESS", 210.0, 210.0, 1.0, "2024-04-15 10:00:00", "2024-04-15 11:00:00", "HOME"),
        ("enc-7", "p-2", "prov-2", "org-1", "pay-1", "INPATIENT", 12400.0, 9920.0, 120.0, "2024-01-05 07:00:00", "2024-01-10 07:00:00", "SNF"),
        ("enc-8", "p-2", "prov-2", "org-1", "pay-1", "INPATIENT", 9800.0, 7840.0, 84.0, "2024-01-28 11:00:00", "2024-01-31 23:00:00", "HOME"),
        ("enc-9", "p-3", "prov-3", "org-1", "pay-4", "EMERGENCY", 2400.0, 1920.0, 14.0, "2024-02-02 21:00:00", "2024-02-03 11:00:00", "HOME"),
        ("enc-10", "p-3", "prov-4", "org-2", "pay-4", "AMBULATORY", 410.0, 328.0, 2.0, "2024-02-18 13:00:00", "2024-02-18 15:00:00", "HOME"),
        ("enc-11", "p-4", "prov-2", "org-1", "pay-1", "INPATIENT", 15600.0, 12480.0, 144.0, "2024-01-12 06:00:00", "2024-01-18 06:00:00", "REHAB"),
        ("enc-12", "p-4", "prov-3", "org-1", "pay-1", "EMERGENCY", 3100.0, 2480.0, 18.0, "2024-02-05 02:00:00", "2024-02-05 20:00:00", "HOME"),
        ("enc-13", "p-5", "prov-5", "org-2", "pay-2", "AMBULATORY", 290.0, 232.0, 1.0, "2024-03-01 09:30:00", "2024-03-01 10:30:00", "HOME"),
        ("enc-14", "p-6", "prov-6", "org-3", "pay-1", "INPATIENT", 8750.0, 7000.0, 68.0, "2024-02-11 15:00:00", "2024-02-14 11:00:00", "HOME"),
        ("enc-15", "p-6", "prov-3", "org-3", "pay-1", "EMERGENCY", 1950.0, 1560.0, 8.0, "2024-03-10 18:00:00", "2024-03-11 02:00:00", "HOME"),
        ("enc-16", "p-7", "prov-6", "org-2", "pay-3", "URGENTCARE", 540.0, 486.0, 3.0, "2024-01-19 16:00:00", "2024-01-19 19:00:00", "HOME"),
        ("enc-17", "p-8", "prov-7", "org-3", "pay-4", "INPATIENT", 11200.0, 8960.0, 108.0, "2024-02-20 08:00:00", "2024-02-24 20:00:00", "HOME"),
        ("enc-18", "p-8", "prov-7", "org-3", "pay-4", "INPATIENT", 7900.0, 6320.0, 60.0, "2024-03-14 09:00:00", "2024-03-16 21:00:00", "HOME"),
        ("enc-19", "p-9", "prov-5", "org-2", "pay-2", "WELLNESS", 225.0, 225.0, 1.0, "2024-03-22 11:00:00", "2024-03-22 12:00:00", "HOME"),
        ("enc-20", "p-10", "prov-8", "org-4", "pay-1", "AMBULATORY", 680.0, 544.0, 3.5, "2024-01-25 08:30:00", "2024-01-25 12:00:00", "HOME"),
        ("enc-21", "p-11", "prov-8", "org-4", "pay-4", "AMBULATORY", 520.0, 416.0, 2.0, "2024-02-27 14:00:00", "2024-02-27 16:00:00", "HOME"),
        ("enc-22", "p-12", "prov-2", "org-1", "pay-1", "INPATIENT", 18200.0, 14560.0, 168.0, "2024-03-02 05:00:00", "2024-03-09 05:00:00", "SNF"),
        ("enc-23", "p-12", "prov-2", "org-1", "pay-1", "INPATIENT", 9400.0, 7520.0, 72.0, "2024-03-25 12:00:00", "2024-03-28 12:00:00", "HOME"),
        ("enc-24", "p-13", "prov-3", "org-1", "pay-3", "EMERGENCY", 1420.0, 1278.0, 5.5, "2024-04-02 22:00:00", "2024-04-03 03:30:00", "HOME"),
        ("enc-25", "p-14", "prov-4", "org-2", "pay-2", "INPATIENT", 5600.0, 4480.0, 52.0, "2024-04-08 09:00:00", "2024-04-10 13:00:00", "HOME"),
        ("enc-26", "p-15", "prov-6", "org-3", "pay-2", "AMBULATORY", 390.0, 312.0, 1.5, "2024-04-12 10:00:00", "2024-04-12 11:30:00", "HOME"),
        ("enc-27", "p-16", "prov-5", "org-2", "pay-4", "URGENTCARE", 610.0, 488.0, 4.0, "2024-04-18 15:00:00", "2024-04-18 19:00:00", "HOME"),
        ("enc-28", "p-17", "prov-1", "org-1", "pay-1", "INPATIENT", 7300.0, 5840.0, 64.0, "2024-04-21 07:00:00", "2024-04-23 23:00:00", "HOME"),
        ("enc-29", "p-18", "prov-3", "org-1", "pay-3", "EMERGENCY", 2150.0, 1935.0, 11.0, "2024-05-01 20:00:00", "2024-05-02 07:00:00", "HOME"),
        ("enc-30", "p-19", "prov-5", "org-2", "pay-2", "WELLNESS", 195.0, 195.0, 1.0, "2024-05-06 09:00:00", "2024-05-06 10:00:00", "HOME"),
        ("enc-31", "p-20", "prov-7", "org-3", "pay-1", "INPATIENT", 10500.0, 8400.0, 90.0, "2023-11-14 08:00:00", "2023-11-18 02:00:00", "HOME"),
        ("enc-32", "p-20", "prov-7", "org-3", "pay-1", "AMBULATORY", 450.0, 360.0, 2.0, "2024-05-11 13:00:00", "2024-05-11 15:00:00", "HOME"),
    ]
    con.executemany("INSERT INTO encounters VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", encounters_rows)

    # 6. Conditions (26 diagnostic records across ICD-10 codes)
    conditions_rows = [
        ("c-1", "p-1", "enc-1", "E11.9", "Type 2 Diabetes Mellitus", "ACTIVE", "2020-03-15", None),
        ("c-2", "p-1", "enc-2", "I10", "Essential Hypertension", "ACTIVE", "2021-06-10", None),
        ("c-3", "p-2", "enc-7", "I50.9", "Heart Failure", "ACTIVE", "2019-11-04", None),
        ("c-4", "p-2", "enc-7", "I10", "Essential Hypertension", "ACTIVE", "2018-05-22", None),
        ("c-5", "p-3", "enc-9", "E11.9", "Type 2 Diabetes Mellitus", "ACTIVE", "2020-08-19", None),
        ("c-6", "p-3", "enc-9", "I10", "Essential Hypertension", "ACTIVE", "2022-01-14", None),
        ("c-7", "p-4", "enc-11", "I50.9", "Heart Failure", "ACTIVE", "2020-04-02", None),
        ("c-8", "p-4", "enc-12", "I10", "Essential Hypertension", "ACTIVE", "2017-09-30", None),
        ("c-9", "p-5", "enc-13", "J45.909", "Unspecified Asthma", "ACTIVE", "2021-03-12", None),
        ("c-10", "p-6", "enc-14", "E11.9", "Type 2 Diabetes Mellitus", "ACTIVE", "2019-07-08", None),
        ("c-11", "p-6", "enc-15", "I10", "Essential Hypertension", "ACTIVE", "2020-10-25", None),
        ("c-12", "p-7", "enc-16", "J45.909", "Unspecified Asthma", "ACTIVE", "2023-02-17", None),
        ("c-13", "p-8", "enc-17", "N18.3", "Chronic Kidney Disease Stage 3", "ACTIVE", "2021-11-09", None),
        ("c-14", "p-8", "enc-17", "E11.9", "Type 2 Diabetes Mellitus", "ACTIVE", "2018-12-01", None),
        ("c-15", "p-9", "enc-19", "E78.5", "Hyperlipidemia", "ACTIVE", "2022-05-16", None),
        ("c-16", "p-10", "enc-20", "I10", "Essential Hypertension", "ACTIVE", "2019-03-29", None),
        ("c-17", "p-11", "enc-21", "E78.5", "Hyperlipidemia", "ACTIVE", "2023-06-11", None),
        ("c-18", "p-12", "enc-22", "I50.9", "Heart Failure", "ACTIVE", "2018-08-14", None),
        ("c-19", "p-12", "enc-22", "N18.3", "Chronic Kidney Disease Stage 3", "ACTIVE", "2020-02-20", None),
        ("c-20", "p-13", "enc-24", "J45.909", "Unspecified Asthma", "ACTIVE", "2024-04-02", None),
        ("c-21", "p-14", "enc-25", "E11.9", "Type 2 Diabetes Mellitus", "ACTIVE", "2021-09-05", None),
        ("c-22", "p-15", "enc-26", "I10", "Essential Hypertension", "ACTIVE", "2022-11-18", None),
        ("c-23", "p-17", "enc-28", "E11.9", "Type 2 Diabetes Mellitus", "ACTIVE", "2017-04-12", None),
        ("c-24", "p-18", "enc-29", "I10", "Essential Hypertension", "ACTIVE", "2023-09-07", None),
        ("c-25", "p-20", "enc-31", "N18.3", "Chronic Kidney Disease Stage 3", "ACTIVE", "2020-05-19", None),
    ]
    con.executemany("INSERT INTO conditions VALUES (?, ?, ?, ?, ?, ?, ?, ?)", conditions_rows)

    # 7. Observations (30 LOINC vital & lab records)
    observations_rows = [
        ("obs-1", "p-1", "enc-1", "8480-6", "Systolic Blood Pressure", 135.0, "mmHg", "2024-01-01"),
        ("obs-2", "p-1", "enc-1", "8462-4", "Diastolic Blood Pressure", 84.0, "mmHg", "2024-01-01"),
        ("obs-3", "p-1", "enc-4", "4548-4", "Hemoglobin A1c", 7.6, "%", "2024-02-10"),
        ("obs-4", "p-1", "enc-6", "8480-6", "Systolic Blood Pressure", 128.0, "mmHg", "2024-04-15"),
        ("obs-5", "p-2", "enc-7", "8480-6", "Systolic Blood Pressure", 152.0, "mmHg", "2024-01-05"),
        ("obs-6", "p-2", "enc-7", "8462-4", "Diastolic Blood Pressure", 94.0, "mmHg", "2024-01-05"),
        ("obs-7", "p-2", "enc-8", "8867-4", "Heart Rate", 88.0, "/min", "2024-01-28"),
        ("obs-8", "p-3", "enc-9", "8480-6", "Systolic Blood Pressure", 146.0, "mmHg", "2024-02-02"),
        ("obs-9", "p-3", "enc-10", "4548-4", "Hemoglobin A1c", 8.2, "%", "2024-02-18"),
        ("obs-10", "p-4", "enc-11", "8480-6", "Systolic Blood Pressure", 158.0, "mmHg", "2024-01-12"),
        ("obs-11", "p-4", "enc-12", "8867-4", "Heart Rate", 96.0, "/min", "2024-02-05"),
        ("obs-12", "p-5", "enc-13", "29463-7", "Body Weight", 61.5, "kg", "2024-03-01"),
        ("obs-13", "p-6", "enc-14", "8480-6", "Systolic Blood Pressure", 142.0, "mmHg", "2024-02-11"),
        ("obs-14", "p-6", "enc-14", "4548-4", "Hemoglobin A1c", 7.9, "%", "2024-02-11"),
        ("obs-15", "p-7", "enc-16", "8867-4", "Heart Rate", 78.0, "/min", "2024-01-19"),
        ("obs-16", "p-8", "enc-17", "8480-6", "Systolic Blood Pressure", 149.0, "mmHg", "2024-02-20"),
        ("obs-17", "p-8", "enc-18", "4548-4", "Hemoglobin A1c", 8.5, "%", "2024-03-14"),
        ("obs-18", "p-9", "enc-19", "29463-7", "Body Weight", 68.0, "kg", "2024-03-22"),
        ("obs-19", "p-10", "enc-20", "8480-6", "Systolic Blood Pressure", 138.0, "mmHg", "2024-01-25"),
        ("obs-20", "p-12", "enc-22", "8480-6", "Systolic Blood Pressure", 162.0, "mmHg", "2024-03-02"),
        ("obs-21", "p-12", "enc-22", "8462-4", "Diastolic Blood Pressure", 98.0, "mmHg", "2024-03-02"),
        ("obs-22", "p-14", "enc-25", "4548-4", "Hemoglobin A1c", 7.4, "%", "2024-04-08"),
        ("obs-23", "p-15", "enc-26", "8480-6", "Systolic Blood Pressure", 134.0, "mmHg", "2024-04-12"),
        ("obs-24", "p-17", "enc-28", "4548-4", "Hemoglobin A1c", 8.1, "%", "2024-04-21"),
        ("obs-25", "p-18", "enc-29", "8480-6", "Systolic Blood Pressure", 144.0, "mmHg", "2024-05-01"),
        ("obs-26", "p-20", "enc-31", "8480-6", "Systolic Blood Pressure", 147.0, "mmHg", "2023-11-14"),
    ]
    con.executemany("INSERT INTO observations VALUES (?, ?, ?, ?, ?, ?, ?, ?)", observations_rows)

    # 8. Claims (24 insurance claims across PAID, DENIED, PENDING)
    claims_rows = [
        ("cl-1", "p-1", "enc-1", "pay-2", 4500.0, 4100.0, 400.0, "PAID", "2024-01-04"),
        ("cl-2", "p-1", "enc-3", "pay-2", 6200.0, 5580.0, 620.0, "PAID", "2024-01-26"),
        ("cl-3", "p-2", "enc-7", "pay-1", 12400.0, 10800.0, 1600.0, "PAID", "2024-01-10"),
        ("cl-4", "p-2", "enc-8", "pay-1", 9800.0, 0.0, 0.0, "DENIED", "2024-01-31"),
        ("cl-5", "p-3", "enc-9", "pay-4", 2400.0, 1920.0, 480.0, "PAID", "2024-02-03"),
        ("cl-6", "p-4", "enc-11", "pay-1", 15600.0, 13200.0, 2400.0, "PAID", "2024-01-18"),
        ("cl-7", "p-4", "enc-12", "pay-1", 3100.0, 0.0, 0.0, "DENIED", "2024-02-05"),
        ("cl-8", "p-5", "enc-13", "pay-2", 290.0, 240.0, 50.0, "PAID", "2024-03-01"),
        ("cl-9", "p-6", "enc-14", "pay-1", 8750.0, 7400.0, 1350.0, "PAID", "2024-02-14"),
        ("cl-10", "p-7", "enc-16", "pay-3", 540.0, 490.0, 50.0, "PAID", "2024-01-19"),
        ("cl-11", "p-8", "enc-17", "pay-4", 11200.0, 9500.0, 1700.0, "PAID", "2024-02-24"),
        ("cl-12", "p-8", "enc-18", "pay-4", 7900.0, 0.0, 0.0, "PENDING", "2024-03-16"),
        ("cl-13", "p-9", "enc-19", "pay-2", 225.0, 225.0, 0.0, "PAID", "2024-03-22"),
        ("cl-14", "p-10", "enc-20", "pay-1", 680.0, 550.0, 130.0, "PAID", "2024-01-25"),
        ("cl-15", "p-11", "enc-21", "pay-4", 520.0, 0.0, 0.0, "DENIED", "2024-02-27"),
        ("cl-16", "p-12", "enc-22", "pay-1", 18200.0, 15470.0, 2730.0, "PAID", "2024-03-09"),
        ("cl-17", "p-13", "enc-24", "pay-3", 1420.0, 1280.0, 140.0, "PAID", "2024-04-03"),
        ("cl-18", "p-14", "enc-25", "pay-2", 5600.0, 4760.0, 840.0, "PAID", "2024-04-10"),
        ("cl-19", "p-16", "enc-27", "pay-4", 610.0, 0.0, 0.0, "PENDING", "2024-04-18"),
        ("cl-20", "p-17", "enc-28", "pay-1", 7300.0, 6205.0, 1095.0, "PAID", "2024-04-23"),
        ("cl-21", "p-18", "enc-29", "pay-3", 2150.0, 0.0, 0.0, "DENIED", "2024-05-02"),
        ("cl-22", "p-20", "enc-31", "pay-1", 10500.0, 8925.0, 1575.0, "PAID", "2023-11-18"),
    ]
    con.executemany("INSERT INTO claims VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", claims_rows)

    # 9. Medications (14 RxNorm pharmacy records)
    medications_rows = [
        ("med-1", "p-1", "enc-1", "pay-2", "860975", "Metformin 500 MG Oral Tablet", 145.0, 3, "2024-01-04", None),
        ("med-2", "p-1", "enc-2", "pay-2", "314076", "Lisinopril 10 MG Oral Tablet", 92.0, 3, "2024-01-19", None),
        ("med-3", "p-2", "enc-7", "pay-1", "200801", "Furosemide 40 MG Oral Tablet", 180.0, 6, "2024-01-10", None),
        ("med-4", "p-2", "enc-7", "pay-1", "314076", "Lisinopril 10 MG Oral Tablet", 110.0, 6, "2024-01-10", None),
        ("med-5", "p-3", "enc-10", "pay-4", "860975", "Metformin 500 MG Oral Tablet", 160.0, 3, "2024-02-18", None),
        ("med-6", "p-4", "enc-11", "pay-1", "200801", "Furosemide 40 MG Oral Tablet", 210.0, 6, "2024-01-18", None),
        ("med-7", "p-5", "enc-13", "pay-2", "745679", "Albuterol 90 MCG Metered Dose Inhaler", 240.0, 2, "2024-03-01", None),
        ("med-8", "p-6", "enc-14", "pay-1", "860975", "Metformin 500 MG Oral Tablet", 155.0, 4, "2024-02-14", None),
        ("med-9", "p-8", "enc-17", "pay-4", "860975", "Metformin 500 MG Oral Tablet", 175.0, 4, "2024-02-24", None),
        ("med-10", "p-9", "enc-19", "pay-2", "197361", "Atorvastatin 20 MG Oral Tablet", 130.0, 3, "2024-03-22", None),
        ("med-11", "p-10", "enc-20", "pay-1", "314076", "Lisinopril 10 MG Oral Tablet", 98.0, 3, "2024-01-25", None),
        ("med-12", "p-12", "enc-22", "pay-1", "200801", "Furosemide 40 MG Oral Tablet", 225.0, 6, "2024-03-09", None),
    ]
    con.executemany("INSERT INTO medications VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", medications_rows)

    # 10. Procedures (12 clinical/surgical procedures)
    procedures_rows = [
        ("proc-1", "p-1", "enc-1", "prov-1", "252416005", "Transthoracic Echocardiography", 1150.0, "2024-01-02"),
        ("proc-2", "p-1", "enc-4", "prov-4", "430193006", "Medication Reconciliation", 140.0, "2024-02-10"),
        ("proc-3", "p-2", "enc-7", "prov-2", "252416005", "Transthoracic Echocardiography", 1280.0, "2024-01-06"),
        ("proc-4", "p-3", "enc-9", "prov-3", "168731009", "Diagnostic Chest X-Ray", 340.0, "2024-02-02"),
        ("proc-5", "p-4", "enc-11", "prov-2", "252416005", "Transthoracic Echocardiography", 1350.0, "2024-01-14"),
        ("proc-6", "p-6", "enc-14", "prov-6", "168731009", "Diagnostic Chest X-Ray", 360.0, "2024-02-12"),
        ("proc-7", "p-8", "enc-17", "prov-7", "252416005", "Transthoracic Echocardiography", 1220.0, "2024-02-21"),
        ("proc-8", "p-10", "enc-20", "prov-8", "73761001", "Diagnostic Colonoscopy", 1850.0, "2024-01-25"),
        ("proc-9", "p-12", "enc-22", "prov-2", "252416005", "Transthoracic Echocardiography", 1420.0, "2024-03-04"),
        ("proc-10", "p-14", "enc-25", "prov-4", "168731009", "Diagnostic Chest X-Ray", 320.0, "2024-04-09"),
    ]
    con.executemany("INSERT INTO procedures VALUES (?, ?, ?, ?, ?, ?, ?, ?)", procedures_rows)

    # 11. Mart Readmission 30d (12 index discharges; 5 true 30-day readmissions, 7 non-readmitted)
    readmission_rows = [
        ("p-1", "enc-1", "enc-3", 18, 1, "ELIGIBLE"),
        ("p-2", "enc-7", "enc-8", 18, 1, "ELIGIBLE"),
        ("p-4", "enc-11", "enc-12", 18, 1, "ELIGIBLE"),
        ("p-6", "enc-14", "enc-15", 25, 1, "ELIGIBLE"),
        ("p-8", "enc-17", "enc-18", 19, 1, "ELIGIBLE"),
        ("p-12", "enc-22", "enc-23", 16, 1, "ELIGIBLE"),
        ("p-1", "enc-3", None, None, 0, "ELIGIBLE"),
        ("p-14", "enc-25", None, None, 0, "ELIGIBLE"),
        ("p-17", "enc-28", None, None, 0, "ELIGIBLE"),
        ("p-20", "enc-31", None, None, 0, "EXEMPT"),
    ]
    con.executemany("INSERT INTO mart_readmission_30d VALUES (?, ?, ?, ?, ?, ?)", readmission_rows)

    # 12. Mart PMPM Cost (18 actuarial member-month records)
    pmpm_rows = [
        ("p-1", "pay-2", "2024-01", 390.0, 60.0, 450.0),
        ("p-1", "pay-2", "2024-02", 260.0, 55.0, 315.0),
        ("p-1", "pay-2", "2024-03", 210.0, 50.0, 260.0),
        ("p-2", "pay-1", "2024-01", 820.0, 120.0, 940.0),
        ("p-2", "pay-1", "2024-02", 540.0, 110.0, 650.0),
        ("p-3", "pay-4", "2024-01", 280.0, 70.0, 350.0),
        ("p-3", "pay-4", "2024-02", 410.0, 85.0, 495.0),
        ("p-4", "pay-1", "2024-01", 910.0, 140.0, 1050.0),
        ("p-4", "pay-1", "2024-02", 490.0, 125.0, 615.0),
        ("p-5", "pay-2", "2024-01", 150.0, 45.0, 195.0),
        ("p-6", "pay-1", "2024-02", 620.0, 95.0, 715.0),
        ("p-8", "pay-4", "2024-02", 780.0, 110.0, 890.0),
        ("p-8", "pay-4", "2024-03", 640.0, 105.0, 745.0),
        ("p-12", "pay-1", "2024-03", 1120.0, 160.0, 1280.0),
        ("p-20", "pay-1", "2023-12", 480.0, 90.0, 570.0),
    ]
    con.executemany("INSERT INTO mart_pmpm_cost VALUES (?, ?, ?, ?, ?, ?)", pmpm_rows)

    # 13. Representative operational records across the 12 additional warehouse tables
    con.executemany(
        "INSERT INTO allergies VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        [
            ("alg-1", "p-1", "enc-1", "7980", "Penicillin", "SEVERE", "MEDICATION", "2020-03-15"),
            ("alg-2", "p-5", "enc-13", "256259004", "Tree Pollen", "MODERATE", "ENVIRONMENT", "2021-03-12"),
        ],
    )
    con.executemany(
        "INSERT INTO immunizations VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        [
            ("imm-1", "p-1", "enc-6", "140", "Influenza Seasonal Injectable", 1, 65.0, "2024-04-15"),
            ("imm-2", "p-9", "enc-19", "208", "SARS-CoV-2 mRNA Booster", 3, 85.0, "2024-03-22"),
        ],
    )
    con.executemany(
        "INSERT INTO careplans VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            ("cp-1", "p-1", "enc-1", "698360004", "Diabetes Self-Management Plan", "E11.9", "ACTIVE", "2024-01-04", "2024-12-31"),
            ("cp-2", "p-2", "enc-7", "736372004", "Heart Failure Discharge Protocol", "I50.9", "ACTIVE", "2024-01-10", "2024-07-10"),
        ],
    )
    con.executemany(
        "INSERT INTO imaging_studies VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            ("img-1", "p-3", "enc-9", "DX", "51185008", "Thoracic Cavity", "1.2.840.10008.5.1.4.1.1.1.1", 340.0, "2024-02-02 22:15:00"),
            ("img-2", "p-4", "enc-11", "US", "80891009", "Cardiac Structure", "1.2.840.10008.5.1.4.1.1.6.1", 890.0, "2024-01-14 10:30:00"),
        ],
    )
    con.executemany(
        "INSERT INTO devices VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        [
            ("dev-1", "p-2", "enc-7", "(01)00844588003288", "14106009", "Cardiac Pacemaker Implant", "2024-01-07", None),
            ("dev-2", "p-1", "enc-4", "(01)00382903294811", "467061001", "Continuous Glucose Monitor", "2024-02-10", None),
        ],
    )
    con.executemany(
        "INSERT INTO supplies VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        [
            ("sup-1", "p-1", "enc-1", "A4253", "Blood Glucose Test Strips (50ct)", 2, 38.0, "2024-01-04"),
            ("sup-2", "p-4", "enc-11", "A4351", "Intermittent Urinary Catheter", 4, 18.5, "2024-01-15"),
        ],
    )
    con.executemany(
        "INSERT INTO payer_transitions VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        [
            ("pt-1", "p-1", "pay-2", None, "SELF", "2021-01-01", "2025-12-31", 7800.0),
            ("pt-2", "p-2", "pay-1", "pay-2", "SELF", "2020-01-01", "2025-12-31", 4200.0),
        ],
    )
    con.executemany(
        "INSERT INTO clinical_notes VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        [
            ("note-1", "p-1", "enc-1", "prov-1", "DISCHARGE_SUMMARY", "Internal Medicine", 640, "2024-01-04 07:45:00"),
            ("note-2", "p-2", "enc-7", "prov-2", "DISCHARGE_SUMMARY", "Cardiology", 890, "2024-01-10 06:50:00"),
        ],
    )
    con.executemany(
        "INSERT INTO lab_orders VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            ("lo-1", "p-1", "enc-4", "prov-4", "4548-4", "Hemoglobin A1c Panel", "ROUTINE", "COMPLETED", "2024-02-10 09:10:00"),
            ("lo-2", "p-8", "enc-17", "prov-7", "24323-8", "Comprehensive Metabolic Panel", "STAT", "COMPLETED", "2024-02-20 08:20:00"),
        ],
    )
    con.executemany(
        "INSERT INTO bed_assignments VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            ("ba-1", "enc-1", "org-1", "MED-SURG-3", "312", "A", "ACUTE", "2024-01-01 08:30:00", "2024-01-04 08:00:00"),
            ("ba-2", "enc-7", "org-1", "ICU-A", "104", "B", "CRITICAL", "2024-01-05 07:15:00", "2024-01-10 07:00:00"),
        ],
    )
    con.executemany(
        "INSERT INTO department_budgets VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        [
            ("bgt-1", "org-1", "Cardiology", 2024, "Q1", 2400000.0, 2310000.0, 90000.0),
            ("bgt-2", "org-1", "Emergency Medicine", 2024, "Q1", 3100000.0, 3245000.0, -145000.0),
        ],
    )
    con.executemany(
        "INSERT INTO audit_events VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        [
            ("aud-1", "prov-1", "p-1", "encounters", "READ", "TREATMENT", "10.24.18.42", "2024-01-01 08:05:00"),
            ("aud-2", "prov-2", "p-2", "conditions", "READ", "TREATMENT", "10.24.19.15", "2024-01-05 07:10:00"),
        ],
    )
