import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from extraction import (  # noqa: E402
    ExtractedField,
    extract_fields,
    needs_second_pass,
    reconcile,
)


def field(fields, name):
    return next(entry for entry in fields if entry.field == name)


CAC_LINES = [
    "CORPORATE AFFAIRS COMMISSION",
    "CERTIFICATE OF INCORPORATION",
    "Company Name: ARNE LOGISTICS LIMITED",
    "RC Number: RC 1234567",
    "Registered Address: 12 Mazi Fedelis Street, Abuja",
    "Date of Issue: 14/03/2021",
]


class TestLabelledReads:
    def test_reads_a_value_written_after_its_label(self):
        fields = extract_fields(CAC_LINES)

        assert field(fields, "organization_name").value == "ARNE LOGISTICS LIMITED"
        assert field(fields, "rc_number").value == "RC1234567"
        assert field(fields, "issued_on").value == "14/03/2021"

    def test_reads_a_value_on_the_line_below_its_label(self):
        fields = extract_fields(["RC Number", "RC1234567"])

        assert field(fields, "rc_number").value == "RC1234567"

    def test_scores_a_labelled_read_above_an_unlabelled_one(self):
        labelled = field(extract_fields(CAC_LINES), "rc_number")
        unlabelled = field(extract_fields(["RC1234567 somewhere on the page"]), "rc_number")

        assert labelled.confidence > unlabelled.confidence

    def test_normalises_the_rc_prefix(self):
        for line in ["RC Number: RC-1234567", "RC Number: rc 1234567", "RC Number: RC1234567"]:
            assert field(extract_fields([line]), "rc_number").value == "RC1234567"

    def test_keeps_a_business_name_prefix(self):
        fields = extract_fields(["Business Name: ARNE STORES", "BN 3456789"])

        assert field(fields, "rc_number").value == "BN3456789"

    def test_does_not_read_a_label_inside_a_word(self):
        fields = extract_fields(["Company Name: ACME CONSULTING LTD", "08031234567"])

        assert field(fields, "tax_identification_number").value is None
        assert field(fields, "identification_number").value is None

    def test_reads_a_name_containing_a_label_as_a_word_part(self):
        fields = extract_fields(["Company Name:", "DANGOTE MINING LIMITED"])

        assert field(fields, "organization_name").value == "DANGOTE MINING LIMITED"


class TestUnlabelledNumbers:
    def test_does_not_guess_a_tin_from_a_bare_number(self):
        # A bare run of digits on a certificate could be anything. Guessing is
        # what produces the confident nonsense a reviewer then has to unpick.
        fields = extract_fields(["Some heading", "12345678901234"])

        assert field(fields, "tax_identification_number").value is None

    def test_reads_a_tin_beside_its_label(self):
        fields = extract_fields(["TIN: 12345678-0001"])

        assert field(fields, "tax_identification_number").value == "12345678-0001"

    def test_reads_a_nin_beside_its_label(self):
        fields = extract_fields(["NIN", "12345678901"])

        assert field(fields, "identification_number").value == "12345678901"

    def test_ignores_a_label_with_no_value_anywhere_near_it(self):
        fields = extract_fields(["Company Name:", "", "RC Number: RC1234567"])

        assert field(fields, "organization_name").value is None


class TestReconciliation:
    def test_keeps_a_field_both_passes_read_the_same(self):
        first = [ExtractedField("rc_number", "RC1234567", 0.9)]
        second = [ExtractedField("rc_number", "RC1234567", 0.7)]

        reconciled = reconcile(first, second)

        assert reconciled[0].value == "RC1234567"
        # The lower of the two: one pass being sure does not make the other right.
        assert reconciled[0].confidence == 0.7

    def test_zeroes_a_field_the_passes_disagreed_on(self):
        first = [ExtractedField("rc_number", "RC1234567", 0.9)]
        second = [ExtractedField("rc_number", "RC1234561", 0.9)]

        reconciled = reconcile(first, second)

        assert reconciled[0].confidence == 0.0

    def test_zeroes_a_field_only_one_pass_found(self):
        first = [ExtractedField("rc_number", "RC1234567", 0.9)]
        second = [ExtractedField("rc_number", None, 0.0)]

        assert reconcile(first, second)[0].confidence == 0.0

    def test_zeroes_a_field_only_the_second_pass_found(self):
        first = [ExtractedField("rc_number", None, 0.0)]
        second = [ExtractedField("rc_number", "RC1234567", 0.9)]

        reconciled = reconcile(first, second)

        assert reconciled[0].value == "RC1234567"
        assert reconciled[0].confidence == 0.0

    def test_reports_a_field_neither_pass_found(self):
        first = [ExtractedField("address", None, 0.0)]
        second = [ExtractedField("address", None, 0.0)]

        reconciled = reconcile(first, second)

        assert reconciled[0].value is None
        assert reconciled[0].confidence == 0.0


def full_name(lines, document_type="identification_card"):
    return field(extract_fields(lines, document_type), "full_name")


class TestFullName:
    def test_orders_a_nin_card_as_first_middle_last(self):
        name = full_name(
            [
                "FEDERAL REPUBLIC OF NIGERIA",
                "NATIONAL IDENTITY CARD",
                "Surname/Nom",
                "ADEBAYO",
                "Given Names/Prénoms",
                "JOHN OLUWASEUN",
                "Date of Birth",
                "01 JAN 1990",
            ]
        )

        assert name.value == "JOHN OLUWASEUN ADEBAYO"
        assert name.confidence == 0.9

    def test_reads_each_part_written_after_its_label(self):
        name = full_name(
            ["Surname: Okafor", "First Name: Chinedu", "Middle Name: Emeka", "NIN: 12345678901"]
        )

        assert name.value == "Chinedu Emeka Okafor"

    def test_reads_a_drivers_licence_with_last_name_and_other_names(self):
        name = full_name(
            ["DRIVER'S LICENCE", "Last Name", "BELLO", "First Name", "AMINA", "Other Names", "HAUWA"]
        )

        assert name.value == "AMINA HAUWA BELLO"

    def test_leaves_out_a_middle_name_printed_as_blank(self):
        assert full_name(["Surname: BELLO", "First Name: AMINA", "Middle Name: NIL"]).value == "AMINA BELLO"
        assert full_name(["Surname: BELLO", "First Name: AMINA", "Middle Name", "Sex F"]).value == "AMINA BELLO"

    def test_drops_titles(self):
        assert full_name(["Surname: BELLO", "First Name: MRS. AMINA"]).value == "AMINA BELLO"

    def test_drops_stray_full_stops_so_both_passes_agree(self):
        assert full_name(["Surname: ADEBAYO", "First Name: JOHN", "Middle Name: O."]).value == "JOHN O ADEBAYO"
        assert full_name(["Surname: ADEBAYO.", "First Name: JOHN"]).value == "JOHN ADEBAYO"

    def test_splits_two_labels_on_one_line(self):
        assert full_name(["Surname ADEBAYO First Name JOHN"]).value == "JOHN ADEBAYO"

    def test_keeps_hyphens_apostrophes_and_letter_case(self):
        assert full_name(["Surname: O'Neil-Ade", "First Name: Ngozi"]).value == "Ngozi O'Neil-Ade"

    def test_reads_a_single_name_line_as_printed(self):
        name = full_name(["NATIONAL DRIVERS LICENCE", "Name: ADEBAYO JOHN", "Date of Birth 01-01-1990"])

        assert name.value == "ADEBAYO JOHN"
        assert name.confidence == 0.9

    def test_prefers_labelled_parts_to_a_single_name_line(self):
        name = full_name(["Full Name: ADEBAYO JOHN", "Surname: ADEBAYO", "First Name: JOHN", "Middle Name: OLU"])

        assert name.value == "JOHN OLU ADEBAYO"

    def test_does_not_read_the_next_label_as_a_name(self):
        name = full_name(["Surname", "First Name", "JOHN"])

        assert name.value is None
        assert name.confidence == 0.0

    def test_does_not_read_a_number_as_a_name(self):
        assert full_name(["Surname: 12345678901", "First Name: JOHN"]).value is None

    def test_does_not_guess_a_name_from_an_unlabelled_headline(self):
        assert full_name(["FEDERAL REPUBLIC OF NIGERIA", "JOHN ADEBAYO"]).value is None

    def test_reads_no_name_from_other_documents(self):
        name = full_name(["Surname: ADEBAYO", "First Name: JOHN"], document_type="cac_document")

        assert name.value is None
        assert name.confidence == 0.0

    def test_needs_a_first_name_and_a_surname(self):
        assert full_name(["Surname: ADEBAYO"]).value is None


class TestShape:
    def test_always_reports_every_field(self):
        assert {entry.field for entry in extract_fields([])} == {
            "organization_name",
            "rc_number",
            "tax_identification_number",
            "identification_number",
            "address",
            "issued_on",
            "full_name",
        }


class TestSecondPass:
    ID_LINES = ["Surname", "ADEBAYO", "First Name", "OLUWASEUN", "NIN", "12345678901"]

    def wants(self, lines, document_type="identification_card", confidence=0.99):
        fields = extract_fields(lines, document_type)
        return needs_second_pass(fields, document_type, lambda _value: confidence, 0.9)

    def test_skips_it_when_the_key_fields_read_cleanly(self):
        assert not self.wants(self.ID_LINES)

    def test_runs_it_when_a_key_field_is_unread(self):
        assert self.wants(self.ID_LINES[:4])

    def test_runs_it_when_a_field_was_read_from_an_unsure_line(self):
        assert self.wants(self.ID_LINES, confidence=0.6)

    def test_does_not_ask_a_cac_certificate_for_a_name(self):
        assert not self.wants(CAC_LINES, document_type="cac")
