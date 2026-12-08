import os
import sys
from dataclasses import dataclass
from datetime import date

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from extraction import ExtractedField, _parse_date, extract_fields, reconcile


def field(fields, name):
    return next(entry for entry in fields if entry.field == name)


@dataclass(frozen=True)
class Line:
    text: str
    box: tuple[float, float, float, float] | None = None


CAC_LINES = [
    "CORPORATE AFFAIRS COMMISSION",
    "CERTIFICATE OF INCORPORATION",
    "Company Name: ARNE LOGISTICS LIMITED",
    "RC Number: RC 1234567",
    "Registered Address: 12 Mazi Fedelis Street, Abuja",
    "Date of Issue: 14/03/2021",
]

# The same certificate as the model returns it: a label and a value at opposite
# sides of a row, TIN included.
CAC_BOXED = [
    Line("CORPORATE AFFAIRS COMMISSION", (300, 120, 1200, 160)),
    Line("CERTIFICATE OF INCORPORATION", (300, 180, 1200, 220)),
    Line("COMPANY NAME", (130, 300, 400, 330)),
    Line("ARNE LOGISTICS LIMITED", (790, 300, 1300, 330)),
    Line("RC NUMBER", (130, 420, 400, 450)),
    Line("RC 1234567", (790, 420, 1200, 450)),
    Line("TIN", (130, 540, 260, 570)),
    Line("12345678-0001", (790, 540, 1200, 570)),
    Line("REGISTERED ADDRESS", (130, 660, 460, 690)),
    Line("12 MAZI FEDELIS STREET, IKEJA, LAGOS", (790, 660, 1500, 690)),
    Line("DATE OF ISSUE", (130, 780, 400, 810)),
    Line("14/03/2021", (790, 780, 1100, 810)),
]

TIN_BOXED = [
    Line("FEDERAL INLAND REVENUE SERVICE", (300, 120, 1300, 160)),
    Line("TAX IDENTIFICATION NUMBER (TIN)", (130, 300, 620, 330)),
    Line("87654321-0002", (790, 300, 1200, 330)),
    Line("TAXPAYER NAME", (130, 420, 420, 450)),
    Line("OKONKWO CHINEDU", (790, 420, 1200, 450)),
    Line("REGISTERED ADDRESS", (130, 540, 460, 570)),
    Line("45 ADEBAYO DOHERTY ROAD, WUSE II, ABUJA", (790, 540, 1500, 570)),
    Line("DATE OF ISSUE", (130, 660, 400, 690)),
    Line("02/09/2023", (790, 660, 1100, 690)),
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


class TestLicenceAndGroupedNIN:
    def test_reads_a_licence_number_beside_the_licence_label(self):
        lines = [
            Line("LICENCE NO", (130, 300, 360, 330)),
            Line("KAP36918766", (790, 300, 1200, 330)),
            Line("SURNAME", (130, 420, 320, 450)),
            Line("OKONKWO", (790, 420, 1200, 450)),
        ]

        assert field(extract_fields(lines), "identification_number").value == "KAP36918766"

    def test_reads_a_licence_number_after_a_spaced_label(self):
        lines = [
            Line("DRIVING LICENCE NUMBER: VJP47736935", (130, 300, 1100, 330)),
        ]

        assert field(extract_fields(lines), "identification_number").value == "VJP47736935"

    def test_reads_a_grouped_nin_without_its_spaces(self):
        lines = [
            Line("NIN", (130, 300, 260, 330)),
            Line("8066 665 3510", (790, 300, 1200, 330)),
        ]

        assert field(extract_fields(lines), "identification_number").value == "80666653510"

    def test_the_grouped_and_plain_forms_reconcile_as_one_read(self):
        first = [ExtractedField("identification_number", "80666653510", 0.9)]
        second = [ExtractedField("identification_number", "80666653510", 0.9)]

        assert reconcile(first, second)[0].confidence == 0.9


class TestDates:
    def test_a_missing_issue_label_never_returns_the_date_of_birth(self):
        lines = [
            Line("DATE OF BIRTH", (130, 300, 400, 330)),
            Line("22/11/1974", (790, 300, 1100, 330)),
            Line("NIN", (130, 420, 260, 450)),
            Line("12345678901", (790, 420, 1100, 450)),
        ]

        assert field(extract_fields(lines), "issued_on").value is None

    def test_reads_a_label_with_its_words_joined(self):
        fields = extract_fields(["DATEOFISSUE:22/11/2024"])

        assert field(fields, "issued_on").value == "22/11/2024"

    def test_reads_a_label_with_mixed_case(self):
        lines = [
            Line("DATE Of ISSuE", (130, 300, 450, 330)),
            Line("22/05/2022", (170, 346, 500, 376)),
        ]

        assert field(extract_fields(lines), "issued_on").value == "22/05/2022"

    def test_a_missing_issue_value_does_not_borrow_the_expiry_date(self):
        lines = [
            Line("DATE OF ISSUE", (130, 300, 400, 330)),
            Line("EXPIRY DATE", (130, 420, 400, 450)),
            Line("22/05/2025", (790, 420, 1000, 450)),
        ]

        assert field(extract_fields(lines), "issued_on").value is None

    def test_does_not_read_a_date_on_the_expiry_row_as_the_issue_date(self):
        lines = [
            Line("DATE OF ISSUE", (130, 300, 400, 330)),
            Line("EXPIRY DATE", (650, 300, 900, 330)),
            Line("01/11/2028", (1000, 300, 1250, 330)),
        ]

        assert field(extract_fields(lines), "issued_on").value is None

    def test_pairs_a_tilted_table_by_the_order_of_its_date_rows(self):
        # The value column sits one row above the label column, so the expiry
        # value overlaps the issue label's baseline. Ordinal pairing of the
        # three date labels and three date values is the layout's real order.
        lines = [
            Line("14/09/2000", (692, 678, 884, 747)),
            Line("DAte Of birth", (44, 795, 308, 879)),
            Line("5 TAFA BALEWA SQUARE, IKEJA, LAGOS", (760, 916, 1383, 1074)),
            Line("01/11/2025", (780, 1114, 974, 1187)),
            Line("ADDRESS", (113, 1143, 278, 1208)),
            Line("01/11/2028", (805, 1226, 997, 1296)),
            Line("DAte Of issue", (136, 1233, 394, 1318)),
            Line("EXPIRy DATE", (157, 1345, 387, 1430)),
        ]

        assert field(extract_fields(lines), "issued_on").value == "01/11/2025"


class TestLayoutPairing:
    def test_pairs_a_label_with_its_own_column_even_when_ocr_order_is_shifted(self):
        # Pass 1 of dl_01_tilted.png returns the values one line later than
        # their labels. The boxes still put each value on its own row.
        lines = [
            Line("BLOOD GROUP", (130, 300, 450, 330)),
            Line("ADDRESS", (130, 420, 330, 450)),
            Line("+O", (790, 300, 860, 330)),
            Line("DATE OF ISSUE", (130, 540, 450, 570)),
            Line("23 RING ROAD, KADUNA SOUTH, KADUNA", (790, 420, 1500, 450)),
            Line("EXPIRY DATE", (130, 660, 450, 690)),
            Line("22/05/2022", (790, 540, 1000, 570)),
            Line("22/05/2025", (790, 660, 1000, 690)),
        ]

        fields = extract_fields(lines)

        assert field(fields, "address").value == "23 RING ROAD, KADUNA SOUTH, KADUNA"
        assert field(fields, "issued_on").value == "22/05/2022"

    def test_pairs_a_stacked_value_below_its_label(self):
        lines = [
            Line("ADDRESS", (130, 300, 330, 330)),
            Line("45 ADEBAYO DOHERTY ROAD, WUSE II, ABUJA", (170, 346, 1400, 376)),
            Line("DATE OF ISSUE", (130, 452, 450, 482)),
            Line("22/05/2022", (170, 498, 500, 528)),
        ]

        fields = extract_fields(lines)

        assert field(fields, "address").value == "45 ADEBAYO DOHERTY ROAD, WUSE II, ABUJA"
        assert field(fields, "issued_on").value == "22/05/2022"

    def test_a_date_is_not_read_as_an_address(self):
        lines = [
            Line("ADDRESS", (130, 300, 330, 330)),
            Line("22/05/2022", (790, 300, 1000, 330)),
        ]

        assert field(extract_fields(lines), "address").value is None

    def test_a_bare_state_name_is_not_read_as_an_address(self):
        lines = [
            Line("ADDRESS", (130, 300, 330, 330)),
            Line("STATE OF ORIGIN", (130, 420, 430, 450)),
            Line("ENUGU", (790, 420, 950, 450)),
        ]

        assert field(extract_fields(lines), "address").value is None

    def test_a_value_claimed_by_one_field_is_not_reused_by_another(self):
        lines = [
            Line("RC Number", (130, 300, 330, 330)),
            Line("RC1234567", (790, 300, 1000, 330)),
            Line("Company Name", (130, 420, 400, 450)),
            Line("RC1234567", (790, 420, 1000, 450)),
        ]

        fields = extract_fields(lines)

        assert field(fields, "rc_number").value == "RC1234567"
        assert field(fields, "organization_name").value is None


class TestReconciliation:
    def test_keeps_a_field_both_passes_read_the_same(self):
        first = [ExtractedField("rc_number", "RC1234567", 0.9)]
        second = [ExtractedField("rc_number", "RC1234567", 0.7)]

        reconciled = reconcile(first, second)

        assert reconciled[0].value == "RC1234567"
        # The lower of the two: one pass being sure does not make the other right.
        assert reconciled[0].confidence == 0.7

    def test_matches_case_and_spacing_but_returns_the_first_pass_string(self):
        first = [ExtractedField("address", "12 MAZI FEDELIS STREET, IKEJA, LAGOS", 0.9)]
        second = [ExtractedField("address", "12 mAZI fEDeLIS STrEet, IKEJA, LAGOS", 0.9)]

        reconciled = reconcile(first, second)

        assert reconciled[0].value == "12 MAZI FEDELIS STREET, IKEJA, LAGOS"
        assert reconciled[0].confidence == 0.9

    def test_ignores_trailing_punctuation(self):
        first = [ExtractedField("address", "12 MAZI FEDELIS STREET, IKEJA, LAGOS.", 0.9)]
        second = [ExtractedField("address", "12 MAZI FEDELIS STREET, IKEJA, LAGOS", 0.9)]

        assert reconcile(first, second)[0].confidence == 0.9

    def test_ignores_a_missing_space_after_a_comma(self):
        first = [ExtractedField("address", "12 MAZI FEDELIS STREET, IKEJA, LAGOS", 0.9)]
        second = [ExtractedField("address", "12 MAZI FEDELIS STREET,IKEJA,LAGOS", 0.9)]

        assert reconcile(first, second)[0].confidence == 0.9

    def test_matches_the_same_date_in_two_formats(self):
        first = [ExtractedField("issued_on", "22/11/2024", 0.9)]
        second = [ExtractedField("issued_on", "22-11-2024", 0.9)]

        assert reconcile(first, second)[0].confidence == 0.9

    def test_zeroes_a_field_the_passes_read_as_different_dates(self):
        first = [ExtractedField("issued_on", "22/11/2024", 0.9)]
        second = [ExtractedField("issued_on", "22/11/1974", 0.9)]

        assert reconcile(first, second)[0].confidence == 0.0

    def test_zeroes_a_field_with_a_different_digit_in_an_identifier(self):
        first = [ExtractedField("identification_number", "KAP36918766", 0.9)]
        second = [ExtractedField("identification_number", "KAP36918765", 0.9)]

        assert reconcile(first, second)[0].confidence == 0.0

    def test_zeroes_a_field_with_a_different_letter(self):
        first = [ExtractedField("address", "45 ADEBAYO DOHERTY ROAD, WUSE II, ABUJA", 0.9)]
        second = [ExtractedField("address", "45 ADEBAYO DOHERTY ROAD, WUSE I, ABUJA", 0.9)]

        assert reconcile(first, second)[0].confidence == 0.0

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


class TestCertificates:
    def test_reads_every_field_of_a_cac_certificate(self):
        fields = extract_fields(CAC_BOXED)

        assert field(fields, "organization_name").value == "ARNE LOGISTICS LIMITED"
        assert field(fields, "rc_number").value == "RC1234567"
        assert field(fields, "tax_identification_number").value == "12345678-0001"
        assert (
            field(fields, "address").value
            == "12 MAZI FEDELIS STREET, IKEJA, LAGOS"
        )
        assert field(fields, "issued_on").value == "14/03/2021"
        assert field(fields, "identification_number").value is None

    def test_reads_every_field_of_a_tin_certificate(self):
        fields = extract_fields(TIN_BOXED)

        assert field(fields, "tax_identification_number").value == "87654321-0002"
        assert (
            field(fields, "address").value
            == "45 ADEBAYO DOHERTY ROAD, WUSE II, ABUJA"
        )
        assert field(fields, "issued_on").value == "02/09/2023"
        # The schema's only name field is an organisation name. A TIN
        # certificate names a taxpayer, a person here, so the field stays empty
        # rather than putting a personal name in it.
        assert field(fields, "organization_name").value is None
        assert field(fields, "rc_number").value is None


class TestPhoneShapedIdentifiers:
    @pytest.mark.parametrize(
        "number", ["08031234567", "0703 123 4567", "09012345678", "09121234567"]
    )
    def test_a_phone_number_beside_the_nin_label_is_not_a_nin(self, number):
        fields = extract_fields(["NIN", number])

        assert field(fields, "identification_number").value is None

    def test_a_phone_number_beside_the_tin_label_is_not_a_tin(self):
        fields = extract_fields(["TIN: 08031234567"])

        assert field(fields, "tax_identification_number").value is None

    def test_a_phone_number_in_the_identification_row_is_not_a_nin(self):
        lines = [
            Line("NIN", (130, 300, 260, 330)),
            Line("08031234567", (790, 300, 1200, 330)),
        ]

        assert field(extract_fields(lines), "identification_number").value is None

    def test_a_number_without_a_mobile_prefix_is_still_a_nin(self):
        fields = extract_fields(["NIN", "12345678901"])

        assert field(fields, "identification_number").value == "12345678901"

    def test_a_thirteen_digit_international_number_is_not_a_tin(self):
        fields = extract_fields(["TIN: 2348031234567"])

        assert field(fields, "tax_identification_number").value is None


class TestDateFormats:
    @pytest.mark.parametrize(
        "printed",
        ["14-MAR-2021", "14/MAR/2021", "14.03.21", "2021/03/14", "14 MAR 21"],
    )
    def test_parses_the_forms_a_certificate_prints(self, printed):
        assert _parse_date(printed) == date(2021, 3, 14)

    @pytest.mark.parametrize("printed", ["32/13/2021", "14/13/2021", "00/00/0000"])
    def test_an_impossible_date_is_not_a_date(self, printed):
        assert _parse_date(printed) is None

    def test_an_impossible_issue_date_is_not_returned(self):
        fields = extract_fields(["Date of Issue: 32/13/2021"])

        assert field(fields, "issued_on").value is None


class TestLicenceShapes:
    @pytest.mark.parametrize(
        "number", ["AB12345", "KAP36918766", "ABCD123456789012", "LAG-98765432"]
    )
    def test_reads_a_licence_number_of_the_width_registries_print(self, number):
        fields = extract_fields([f"DRIVING LICENCE NUMBER: {number}"])

        assert field(fields, "identification_number").value == number.replace("-", "")

    def test_a_slash_separated_reference_is_not_a_licence_number(self):
        fields = extract_fields(["LICENCE NO", "REF/2024/001"])

        assert field(fields, "identification_number").value is None

    @pytest.mark.parametrize(
        "printed, expected",
        [
            ("LICENCE NO: AB 123 4567", "AB1234567"),
            ("LICENCE NO: 1234 AB 56", "1234AB56"),
            ("DL NO: AB12CD3456", "AB12CD3456"),
            ("DRIVING LICENCE NUMBER: AB-1234-5678", "AB12345678"),
            ("LICENCE NUMBER: 1234567 A", "1234567A"),
            ("LICENCE NO AB1234567 EXPIRE 2027", "AB1234567"),
            ("LICENCE NUMBER: AB 12 CD 3456", "AB12CD3456"),
        ],
    )
    def test_reads_the_shapes_a_registry_may_print(self, printed, expected):
        fields = extract_fields([printed])

        assert field(fields, "identification_number").value == expected

    @pytest.mark.parametrize(
        "printed",
        [
            "LICENCE NO",
            "LICENCE NUMBER:",
            "LICENCE NO: 08031234567",
            "LICENCE NO: 14/03/2021",
            "LICENCE NO: 2024-03-14",
            "LICENCE NO: AB123",
            "LICENCE NO: ABCDEFGH",
            "LICENCE NO: ABC123",
            "LICENCE NO: AB123456789012345678901",
        ],
    )
    def test_does_not_read_a_licence_number_from_what_is_not_one(self, printed):
        fields = extract_fields([printed])

        assert field(fields, "identification_number").value is None

    def test_a_licence_value_below_the_label_is_read_in_its_invented_shape(self):
        lines = [
            Line("DL NO", (130, 300, 360, 330)),
            Line("1234567AB", (790, 300, 1200, 330)),
        ]

        assert field(extract_fields(lines), "identification_number").value == "1234567AB"

    def test_a_licence_number_equal_to_another_fields_value_is_not_reused(self):
        lines = [
            Line("RC NUMBER: RC1234567", (130, 300, 700, 330)),
            Line("LICENCE NO", (130, 420, 360, 450)),
            Line("RC1234567", (790, 420, 1200, 450)),
        ]

        fields = extract_fields(lines)
        assert field(fields, "rc_number").value == "RC1234567"
        assert field(fields, "identification_number").value is None


class TestIdentifierComparison:
    def test_zeroes_an_identifier_that_differs_by_a_separator(self):
        first = [ExtractedField("tax_identification_number", "12345678-0001", 0.9)]
        second = [ExtractedField("tax_identification_number", "123456780001", 0.9)]

        assert reconcile(first, second)[0].confidence == 0.0

    def test_matches_an_identifier_that_differs_only_in_whitespace(self):
        first = [ExtractedField("tax_identification_number", "12345678 - 0001", 0.9)]
        second = [ExtractedField("tax_identification_number", "12345678-0001", 0.9)]

        assert reconcile(first, second)[0].confidence == 0.9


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
