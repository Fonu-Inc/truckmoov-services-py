import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from extraction import ExtractedField, extract_fields, reconcile  # noqa: E402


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


class TestShape:
    def test_always_reports_every_field(self):
        assert {entry.field for entry in extract_fields([])} == {
            "organization_name",
            "rc_number",
            "tax_identification_number",
            "identification_number",
            "address",
            "issued_on",
        }
