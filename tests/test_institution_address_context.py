import unittest

from chronotome_core.institution_address_context import resolve_institution_address_context


class InstitutionAddressContextTest(unittest.TestCase):
    def test_generic_nit_uses_a_verified_locality(self):
        cases = [
            (
                "Natl Inst Technol",
                "Natl Inst Technol, Dept Informat Technol, Raipur 492010, Chhattisgarh, India",
                "Raipur",
            ),
            (
                "National Institute of Technology",
                "National Institute of Technology, Tiruchirappalli - 620015, Tamil Nadu, India",
                "Tiruchirappalli",
            ),
            (
                "Natl Inst. Technol.",
                "Natl Inst. Technol., Department of Computer Science, Trichy, India",
                "Tiruchirappalli",
            ),
            (
                "National Institute Technology",
                "National Institute Technology, Rourkela 769008, Orissa, India",
                "Rourkela",
            ),
            (
                "Natl Inst Technol",
                "Natl Inst Technol, Dept Elect Engn, Silchar, Assam 788010, India",
                "Silchar",
            ),
        ]
        for raw, address, campus in cases:
            with self.subTest(address=address):
                self.assertEqual(
                    resolve_institution_address_context(raw, address),
                    (True, f"National Institute of Technology {campus}"),
                )

    def test_nit_localities_disambiguate_by_region_and_postcode(self):
        for suffix, campus in (
            ("Kurukshetra, Haryana, India", "Kurukshetra"),
            ("Patna 800005, Bihar, India", "Patna"),
            ("Warangal, Telangana, India", "Warangal"),
            ("Hanamkonda 506004, India", "Warangal"),
            ("Hamirpur, HP, India", "Hamirpur"),
            ("Durgapur, India", "Durgapur"),
            ("Surathkal 575025, Karnataka, India", "Karnataka"),
            ("Srinagar 190006, J&K, India", "Srinagar"),
            ("Srinagar 246174, Uttarakhand, India", "Uttarakhand"),
            ("Jamshedpur 831014, India", "Jamshedpur"),
            ("Pondicherry 609609, Karaikal, India", "Puducherry"),
            ("Dimapur, Nagaland, India", "Nagaland"),
            ("Imphal, Manipur, India", "Manipur"),
            ("Thiruchirappalli, Tamil Nadu, India", "Tiruchirappalli"),
            ("Jote, Arunachal Prade, India", "Arunachal Pradesh"),
            ("Agartala, Tripura, India", "Agartala"),
            ("Ravangla, Sikkim, India", "Sikkim"),
            ("Chaltlang, Mizoram, India", "Mizoram"),
            ("Tadepalligudem, Andhra Pradesh, India", "Andhra Pradesh"),
            ("Shillong, Meghalaya, India", "Meghalaya"),
        ):
            for name in ("Natl Inst Technol", "National Institute of Technology", "NIT"):
                with self.subTest(suffix=suffix, name=name):
                    self.assertEqual(resolve_institution_address_context(name, f"{name}, Dept X, {suffix}"),
                                     (True, f"National Institute of Technology {campus}"))

    def test_countries_and_cities_distinguish_shared_short_names(self):
        for raw, place, expected in (
            ("Asia Univ", "Taichung 413, Taiwan", "Asia University (Taiwan)"),
            ("Asia Univ", "Taichung, Taiwan, Province of China", "Asia University (Taiwan)"),
            ("Asia Univ", "Tokyo 1800022, Japan", "Asia University (Japan)"),
            ("Asia Univ", "Tokyo, Taiwan", None),
            ("Asia Univ", "Tokyo, Taichung, Taiwan", None),
            ("Univ Georgia", "Athens, GA 30602 USA", "University of Georgia (United States)"),
            ("Univ Georgia", "Tbilisi 0171, Georgia", "University of Georgia (Georgia)"),
            ("China Med Univ", "Shenyang, Liaoning, Peoples R China", "China Medical University (China)"),
            ("China Med Univ", "Taichung 404, Taiwan", "China Medical University (Taiwan)"),
        ):
            with self.subTest(place=place):
                self.assertEqual(resolve_institution_address_context(raw, f"{raw}, {place}"), (True, expected))

    def test_generic_nit_remains_unresolved_when_context_is_not_unique(self):
        raw = "Natl Inst Technol"
        for suffix in (
            ", India",
            ", 492010, India",
            ", Patna, Haryana, India",
            ", Srinagar, India",
            ", Srinagar 190006, Uttarakhand, India",
            ", Srinagar 246174, Jammu & Kashmir, India",
            ", Sikkim 737139, India",
            ", Patna, Kurukshetra, India",
            ", NIT Patna, Kurukshetra, India",
            ", Hamirpur, India",
            ", Patna 800005, Nepal",
            ", Raipur 492010, Madhya Pradesh, India",
            ", Raipur 620015, India",
            ", Raipur, Tiruchirappalli, India",
            ", Raipur, Patna, India",
            ", Dept of Raipur Studies, India",
            ", Raipur Road, India",
            ", Separate University, Raipur, India",
            ", Raipur, United States",
            "; Separate University, Raipur, India",
        ):
            with self.subTest(suffix=suffix):
                self.assertEqual(resolve_institution_address_context(raw, raw + suffix), (True, None))

    def test_explicit_campus_is_evidence_independent_of_postal_metadata(self):
        raw = "NIT Raipur"
        self.assertEqual(
            resolve_institution_address_context(raw, raw + ", Madhya Pradesh, India"),
            (True, "National Institute of Technology Raipur"),
        )
        self.assertEqual(
            resolve_institution_address_context(raw, raw + ", Silchar, India"),
            (True, None),
        )

    def test_generic_nust_uses_country_and_corroborating_address_evidence(self):
        pakistan = "National University of Sciences and Technology (NUST)"
        romania = "National University of Science and Technology POLITEHNICA Bucharest"
        cases = (
            ("Natl Univ Sci & Technol", "Dept Elect Engn, Islamabad, Pakistan", pakistan),
            ("National University of Sciences and Technology", "Islamabad 44000 Pakistan", pakistan),
            ("Natl Univ Sci & Technol", "Pakistan Navy Engn Coll, Karachi 75350, Pakistan", pakistan),
            ("Natl Univ Sci & Technol", "Military College of Signals, Rawalpindi, Pakistan", pakistan),
            ("Natl Univ Sci & Technol", "Politehn Bucharest, Bucharest, Romania", romania),
            ("National University of Science and Technology",
             "Splaiul Independenței 313, București 060042, România", romania),
        )
        for raw, suffix, target in cases:
            with self.subTest(suffix=suffix):
                self.assertEqual(
                    resolve_institution_address_context(raw, f"{raw}, {suffix}"),
                    (True, target),
                )

    def test_generic_nust_context_must_not_be_ambiguous(self):
        raw = "Natl Univ Sci & Technol"
        for suffix in (
            "Pakistan",
            "Romania",
            "Islamabad",
            "Islamabad, Norway",
            "Islamabad, Bucharest, Romania",
            "Separate University, Islamabad, Pakistan",
            "Department of Islamabad Studies, Pakistan",
            "Karachi, Pakistan",
            "Dept Informat Secur, Rawalpindi 46600, Pakistan",
            "Bucharest, Romania",
            "060042, Bucharest, Romania",
            "313 Splaiul Independenței, Bucharest, Romania",
            "Politehn Bucharest, Bucharest, Pakistan",
            "Islamabad, Lahore, Pakistan",
            "Islamabad, Romania, Pakistan",
            "Islamabad, Pakistan; Politehn Bucharest, Bucharest, Romania",
        ):
            with self.subTest(suffix=suffix):
                self.assertEqual(
                    resolve_institution_address_context(raw, f"{raw}, {suffix}"),
                    (True, None),
                )

    def test_short_engineering_university_uses_city_and_country(self):
        raw = "Univ Engn & Technol"
        for suffix, label in (
            ("Dept Comp Engn, Lahore 54890, Pakistan", "University of Engineering and Technology Lahore"),
            ("Dept Comp Sci, Taxila 47080, Pakistan", "University of Engineering and Technology Taxila"),
            ("Peshawar, 25120, Pakistan", "University of Engineering and Technology Peshawar"),
            ("VNU, Hanoi, Viet Nam", "VNU University of Engineering and Technology"),
            ("Vietnam Natl Univ, Hanoi 8443754, Vietnam", "VNU University of Engineering and Technology"),
        ):
            with self.subTest(suffix=suffix):
                self.assertEqual(resolve_institution_address_context(raw, f"{raw}, {suffix}"), (True, label))

    def test_short_science_university_uses_corroborating_context_when_needed(self):
        raw = "Univ Sci & Technol"
        for suffix, label in (
            ("Dept Elect Engn, Bannu, Pakistan", "University of Science and Technology Bannu"),
            ("Univ Danang, Da Nang 550000, Vietnam",
             "The University of Danang – University of Science and Technology"),
            ("ICT Informat Secur Engn, Daejeon, South Korea", "Korea University of Science and Technology"),
            ("Fac Comp & IT, Sana’a, Yemen", "University of Science and Technology, Sana'a"),
            ("Dept Biomed Engn, Sanaa, Yemen", "University of Science and Technology, Sana'a"),
            ("Informat Technol Dept, Aden, Yemen", "University of Science and Technology, Aden"),
        ):
            with self.subTest(suffix=suffix):
                self.assertEqual(resolve_institution_address_context(raw, f"{raw}, {suffix}"), (True, label))

    def test_short_university_does_not_guess_from_incomplete_or_conflicting_addresses(self):
        for raw, suffix in (
            ("Univ Engn & Technol", "Lahore"),
            ("Univ Engn & Technol", "Pakistan"),
            ("Univ Engn & Technol", "Lahore, Vietnam"),
            ("Univ Engn & Technol", "Dept of Lahore Studies, Pakistan"),
            ("Univ Engn & Technol", "Lahore 548900, Pakistan"),
            ("Univ Engn & Technol", "Peshawar 2500, Pakistan"),
            ("Univ Engn & Technol", "Lahore 47080, Pakistan"),
            ("Univ Engn & Technol", "Lahore, Islamabad, Pakistan"),
            ("Univ Engn & Technol", "Karachi, Lahore, Pakistan"),
            ("Univ Engn & Technol", "Lahore, Pakistan, Vietnam"),
            ("Univ Engn & Technol", "Independent University, Lahore, Pakistan"),
            ("Univ Engn & Technol", "Dept Comp Sci RCET, Lahore, Pakistan"),
            ("Univ Engn & Technol", "Mardan 23200, Pakistan"),
            ("Univ Engn & Technol", "Hanoi, Vietnam"),
            ("Univ Engn & Technol", "Hanoi, Viet Nam; VNU, Vietnam"),
            ("Univ Sci & Technol", "Da Nang, Vietnam"),
            ("Univ Sci & Technol", "Univ Da Nang, Hanoi, Vietnam"),
            ("Univ Sci & Technol", "Daejeon, South Korea"),
            ("Univ Sci & Technol", "Informat Technol Dept, Sana'a, Yemen"),
            ("Univ Sci & Technol", "Daejeon, Yemen"),
            ("University of Engineering & Technology", ""),
        ):
            with self.subTest(raw=raw, suffix=suffix):
                self.assertEqual(resolve_institution_address_context(raw, f"{raw}, {suffix}"), (True, None))

    def test_does_not_change_other_names(self):
        for raw in (
            None,
            "Indian Inst Technol",
            "NIT Research Center",
            "National Institute of Technology Karnataka",
            "National Institute of Technology (KOSEN)",
            "Research Group at the National Institute of Technology",
            "Natl Univ Sci & Technol Politehn Bucharest",
            "Jordan Univ Sci & Technol",
            "Univ Engn & Technol Mardan",
        ):
            with self.subTest(raw=raw):
                self.assertEqual(
                    resolve_institution_address_context(raw, "Raipur, India"), (False, None)
                )
