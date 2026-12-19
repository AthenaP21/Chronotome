"""Regression coverage for explicit institutions and unresolved affiliations."""

import io
import json
import unittest

import pandas as pd

from chronotome_core.entity_resolution import (
    ResolutionStats,
    clean_affiliations,
    extract_institution_custom,
    resolve_entities,
    standardize_institution_name,
    validate_institution_alias_json,
)


class InstitutionParserTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lookup = validate_institution_alias_json()["lookup"]

    def raw(self, affiliation):
        return extract_institution_custom(clean_affiliations(affiliation), self.lookup)

    def standardized(self, affiliation):
        return standardize_institution_name(self.raw(affiliation), self.lookup, ResolutionStats())

    def test_mbzuai_acronym_and_full_name_resolve_to_one_institution(self):
        university = "Mohamed bin Zayed University of Artificial Intelligence"
        for name in ("MBZUAI", "mbzuai", university, university + " (MBZUAI)",
                     "Mohamed Bin Zayed Univ Artificial Intelligence",
                     "Mohamed Bin Zayed Univ Artificial Intelligence MBZ",
                     "Mohamed Bin Zayed Univ Artificial Intelligence MB"):
            with self.subTest(name=name):
                self.assertEqual(self.standardized(f"{name}, Abu Dhabi, United Arab Emirates"), university)
        for name in ("MB", "MBZ", "Zayed University", "Mohamed Bin Zayed University for Humanities"):
            with self.subTest(name=name):
                self.assertNotEqual(self.standardized(f"{name}, Abu Dhabi, United Arab Emirates"), university)

    def test_promoted_cuza_names_keep_the_romanian_display_label(self):
        names = [
            "Universitatea „Alexandru Ioan Cuza” din Iași",
            "Universitatea Alexandru Ioan Cuza din Iasi",
            "Alexandru Ioan Cuza University of Iasi",
            '"Alexandru Ioan Cuza" University of Iasi',
            "Alexandru Ioan Cuza Univ",
            "AI Cuza Univ IASI",
            "A1 ICuza Univ",
            "UAIC",
        ]
        result = resolve_entities(pd.DataFrame({"Affiliations": [f"{name}, Iasi, Romania" for name in names]}))
        self.assertEqual(result["affiliations"]["Institution_Extracted"].tolist(), [names[0]] * len(names))
        self.assertNotEqual(self.standardized("Univ Iasi, Iasi, Romania"), names[0])

    def test_explicit_institution_outranks_an_unregistered_abbreviated_unit(self):
        self.assertEqual(
            self.raw("Vellore Inst Technol, Sch Informat Technol & Engn, Vellore 632014, Tamil Nadu, India"),
            "Vellore Inst Technol",
        )
        self.assertEqual(
            self.standardized("SmartThings R&D Group, Samsung Electronics, Suwon, South Korea"),
            "Samsung Electronics",
        )
        self.assertNotEqual(
            self.standardized("SmartThings R&D Group, Suwon, South Korea"),
            "Samsung Electronics",
        )

    def test_address_numbers_and_roles_are_not_organization_names(self):
        examples = [
            "POB 610, Nairobi, Kenya", "GPO Box 42, London, England",
            "3 Example Court, London, England", "1-12-3 Example, Tokyo, Japan",
            "Univ Murcia, Calle Campus Univ, Murcia, Spain",
            "Strategic planning consultant, Highmark Wholecare",
            "Sr Cyber Secur Consultant, SecureWorks, Providence, USA",
        ]
        result = resolve_entities(pd.DataFrame({"Affiliations": examples}))
        self.assertEqual(result["affiliations"]["Institution_Raw"].tolist(),
                         ["Univ Murcia", "Highmark Wholecare", "SecureWorks"])
        self.assertEqual(result["audit"]["unresolved_institutions"]["Occurrences"].sum(), 4)

    def test_generic_school_does_not_replace_a_named_institution_or_specific_school(self):
        result = resolve_entities(pd.DataFrame({"Affiliations": [
            "CQUniv, Sch Engn & Technol, Rockhampton, Australia",
            "Tecnol Monterrey, Sch Business, Monterrey, Mexico",
            "Tecnol Monterrey, EGADE Business Sch, Monterrey, Mexico",
        ]}))
        self.assertEqual(result["affiliations"]["Institution_Extracted"].tolist()[:2],
                         ["CQUniversity Australia", "Tecnológico de Monterrey"])
        self.assertEqual(result["affiliations"].iloc[2]["Institution_Raw"], "EGADE Business Sch")

    def test_reviewed_spellings_in_bundled_dictionary(self):
        for raw, target in (
            ("Natl Res Council Italy CNR", "National Research Council of Italy (CNR)"),
            ("Univ Basque Country UPV EHU", "University of the Basque Country (UPV/EHU)"),
            ("Univ Engn & Technol Taxila", "University of Engineering and Technology Taxila"),
            ("NIT Patna", "National Institute of Technology Patna"),
            ("Univ Sfax", "University of Sfax"),
            ("Hamad Bin Khalifa Univ", "Hamad Bin Khalifa University"),
        ):
            with self.subTest(raw=raw):
                self.assertEqual(self.standardized(raw), target)

    def test_generic_nit_requires_address_context_even_with_a_supplied_alias(self):
        dictionary = io.BytesIO(json.dumps({
            "Wrong aggregate node": ["Natl Inst Technol"],
        }).encode())
        result = resolve_entities(pd.DataFrame({"Affiliations": [
            "Natl Inst Technol, Dept Informat Technol, Raipur 492010, Chhattisgarh, India",
            "Natl Inst Technol, Dept Informat Technol, Raipur 492010, Madhya Pradesh, India",
            "Natl Inst Technol, India",
        ]}), alias_json_file=dictionary)
        self.assertEqual(result["article_summary"]["Institutions_Extracted"].tolist(),
                         [["National Institute of Technology Raipur"], [], []])
        self.assertEqual(result["article_summary"]["Institutions_Network_Eligible"].tolist(),
                         [["National Institute of Technology Raipur"], [], []])
        self.assertEqual(result["article_summary"]["Countries_Extracted"].tolist(), [["India"]] * 3)
        self.assertEqual(result["affiliations"]["Institution_Raw"].tolist(), ["Natl Inst Technol"])
        self.assertEqual(result["audit"]["unresolved_institutions"]["Occurrences"].sum(), 2)

    def test_generic_nust_uses_country_and_independent_address_evidence(self):
        generic = "Natl Univ Sci & Technol"
        pakistan_nust = "National University of Sciences and Technology (NUST)"
        politehnica = "National University of Science and Technology POLITEHNICA Bucharest"
        dictionary = io.BytesIO(json.dumps({"Incorrect combined node": [generic]}).encode())
        result = resolve_entities(pd.DataFrame({"Affiliations": [
            f"{generic}, Dept Elect Engn, Islamabad, Pakistan",
            f"{generic}, Politehn Bucharest, 313 Splaiul Independentei, Bucharest 060042, Romania",
            f"{generic}, Pakistan",
            f"{generic}, Bucharest, Romania",
        ]}), alias_json_file=dictionary)
        expected = [[pakistan_nust], [politehnica], [], []]
        for column in ("Institutions_Extracted", "Institutions_Network_Eligible"):
            self.assertEqual(result["article_summary"][column].tolist(), expected)
        self.assertEqual(result["article_summary"]["Countries_Extracted"].tolist(),
                         [["Pakistan"], ["Romania"], ["Pakistan"], ["Romania"]])
        self.assertEqual(result["affiliations"]["Institution_Raw"].tolist(), [generic, generic])
        self.assertEqual(result["audit"]["unresolved_institutions"]["Occurrences"].sum(), 2)
        self.assertEqual(result["joint_affiliation_credits"], {})

    def test_short_universities_keep_named_constituents_and_reject_global_aliases(self):
        uet = "Univ Engn & Technol"
        ust = "Univ Sci & Technol"
        dictionary = io.BytesIO(json.dumps({
            "Vietnam National University": ["Vietnam Natl Univ"],
            "University of Danang": ["Univ Danang"],
            "Wrong aggregate node": [uet, ust],
        }).encode())
        result = resolve_entities(pd.DataFrame({"Affiliations": [
            f"Vietnam Natl Univ, {uet}, Hanoi, Vietnam",
            f"Univ Danang, {ust}, Danang, Vietnam",
            f"{uet}, Taxila 47080, Pakistan",
            f"{ust}, Bannu, Pakistan",
            f"{uet}, Islamabad, Pakistan",
            f"{ust}, Daejeon, South Korea",
        ]}), alias_json_file=dictionary)
        expected = [
            ["VNU University of Engineering and Technology"],
            ["The University of Danang – University of Science and Technology"],
            ["University of Engineering and Technology Taxila"],
            ["University of Science and Technology Bannu"],
            [],
            [],
        ]
        for column in ("Institutions_Extracted", "Institutions_Network_Eligible"):
            self.assertEqual(result["article_summary"][column].tolist(), expected)
        self.assertEqual(result["affiliations"]["Institution_Raw"].tolist(), [uet, ust, uet, ust])
        self.assertEqual(result["article_summary"]["Countries_Extracted"].tolist(),
                         [["Viet Nam"], ["Viet Nam"], ["Pakistan"], ["Pakistan"], ["Pakistan"], ["South Korea"]])
        self.assertEqual(result["audit"]["unresolved_institutions"]["Occurrences"].sum(), 2)
        self.assertTrue(result["audit"]["multiple_named_institutions"].empty)
        self.assertFalse(result["joint_affiliation_credits"])

    def test_alias_lookup_uses_expanded_keys_without_clobbering_literal_keys(self):
        self.assertEqual(
            self.standardized("CNES Ctr Spatial Toulouse, 18 Ave Edouard Belin, France"),
            "National Centre for Space Studies (CNES)",
        )
        custom = validate_institution_alias_json(io.BytesIO(json.dumps({
            "Organization One": ["Ion Tech"],
            "Organization Two": ["Ion Technology"],
        }).encode()))
        self.assertEqual(len(custom["collisions"]), 1)
        self.assertEqual(custom["collisions"].iloc[0]["Origin"], "Normalized JSON alias")
        for alias, expected in (
            ("Ion Tech", "Organization One"), ("Ion Technology", "Organization Two"),
        ):
            self.assertEqual(
                standardize_institution_name(alias, custom["lookup"], ResolutionStats()), expected,
            )

    def test_addresses_and_acronym_substrings_do_not_win(self):
        cases = {
            "McGill Space Inst, 3550 Rue Univ, Montreal, PQ H3A 2A7, Canada": "McGill Space Inst",
            "Canadian Inst Adv Res, MaRS Ctr, 661 Univ Ave, Toronto, Canada": "Canadian Inst Adv Res",
            "Institut UTINAM - Univers, Atmosphere et environnement, Besancon, France": "Institut UTINAM - Univers",
            "Penn State Lehigh Valley, Center Valley, PA, United States": "Penn State Lehigh Valley",
            "Carleton Coll, One North Coll St, Northfield, MN 55057 USA": "Carleton Coll",
            "Pomona Coll, Dept Phys & Astron, 333 N Coll Way, Claremont, CA 91711 USA": "Pomona Coll",
            "Milky Way Research Center, Cambridge, United Kingdom": "Milky Way Research Center",
            "4Pharma Ltd, Turku, Finland": "4Pharma Ltd",
            "Biopharmaceutics & Specialty Dosage Forms Preclinical Development, "
            "Merck & Co., Inc., Rahway, NJ, United States": "Merck & Co.",
        }
        for affiliation, expected in cases.items():
            with self.subTest(affiliation=affiliation):
                self.assertEqual(self.raw(affiliation), expected)

    def test_multilingual_names_and_qualifiers_keep_campus_information(self):
        cases = {
            "Department of Computer Science, Helsingin Yliopisto, Helsinki, Finland":
                "Helsingin Yliopisto",
            "Department of Astronomy, Institut Teknologi Bandung, Bandung, Indonesia":
                "Institut Teknologi Bandung",
            "Dept of Engineering, JAIN (Deemed-to-be University), Bengaluru, India":
                "JAIN (Deemed-to-be University)",
            "School of Control Engineering, China University of Petroleum (East China), Qingdao, China":
                "China University of Petroleum (East China)",
            "Department of Physics, University of Maryland, College Park, MD, USA":
                "University of Maryland, College Park",
            "Department of Computer Science, Universiteit Maastricht, Maastricht, Netherlands":
                "Universiteit Maastricht",
            "Department of Engineering, Universitetet i Agder, Grimstad, Norway":
                "Universitetet i Agder",
            "Department of Physics, Universitetet i Oslo, Oslo, Norway":
                "Universitetet i Oslo",
            "Department of Mathematics, Univerza v Ljubljani, Ljubljana, Slovenia":
                "Univerza v Ljubljani",
            "Department of Radiology, Universitatsklinikum Freiburg, Freiburg im Breisgau, Germany":
                "Universitatsklinikum Freiburg",
            "Department of Radiation Oncology, UniversitatsSpital Zurich, Zurich, ZH, Switzerland":
                "UniversitatsSpital Zurich",
        }
        for affiliation, expected in cases.items():
            with self.subTest(affiliation=affiliation):
                self.assertEqual(self.raw(affiliation), expected)

        # Language recognition does not decide between a named unit and a parent.
        self.assertEqual(
            self.raw("Birkeland Centre for Space Science, Universitetet i Bergen, Bergen, Hordaland, Norway"),
            "Birkeland Centre for Space Science",
        )

    def test_university_park_is_not_an_institution_or_joint_candidate(self):
        penn_state = "Pennsylvania State University"
        penn = "University of Pennsylvania"
        result = resolve_entities(pd.DataFrame({
            "Affiliations": [
                "Penn State Univ, Dept Astron, University Pk, PA 16802 USA",
                "Penn State Astrobiol Res Ctr, University Pk, PA 16802 USA",
                "Ctr Exoplanets & Habitable Worlds, University Pk, PA 16802 USA",
                "Department of Physics and Astronomy, University of Pennsylvania, Philadelphia, PA, United States",
                "University Pk, PA 16802 USA",
                "Univ Pk., PA 16802 USA",
                "Penn State Lehigh Valley, Center Valley, PA, United States",
            ],
        }))
        expected = [[penn_state], [penn_state], [penn_state], [penn], [], [], ["PENN State Lehigh Valley"]]
        for column in ("Institutions_Extracted", "Institutions_Network_Eligible"):
            self.assertEqual(result["article_summary"][column].tolist(), expected)
        self.assertTrue(result["audit"]["multiple_named_institutions"].empty)
        self.assertEqual(result["article_summary"]["Countries_Extracted"].tolist(), [["United States"]] * 7)

        # A user-supplied dictionary cannot turn a bare locality into an affiliation.
        stale = io.BytesIO(json.dumps({
            penn_state: ["Penn State Univ"],
            penn: ["University Pk"],
        }).encode())
        result = resolve_entities(pd.DataFrame({
            "Affiliations": ["Penn State Univ, Univ Pk., PA 16802 USA"],
        }), alias_json_file=stale)
        self.assertEqual(result["article_summary"]["Institutions_Extracted"].iat[0], [penn_state])
        self.assertTrue(result["audit"]["multiple_named_institutions"].empty)

    def test_max_planck_rolls_up_without_capturing_bare_max_or_road(self):
        self.assertEqual(
            self.standardized(
                "International Faculty, Administrative Headquarters of the Max Planck Society, "
                "Munich, Bayern, Germany"
            ),
            "Max Planck Institute",
        )
        self.assertEqual(
            self.standardized("Max-Planck-Institut für Astronomie, Heidelberg, Germany"),
            "Max Planck Institute",
        )
        self.assertNotEqual(
            self.standardized("Max Delbrück Center, Berlin, Germany"), "Max Planck Institute",
        )
        self.assertIsNone(self.raw("Max-Planck-Strasse 5, Munich, Germany"))

    def test_joint_addresses_keep_existing_alias_without_generic_group_loss(self):
        self.assertEqual(
            self.standardized("ESAC, Ctr Astrobiol CSIC INTA, Madrid, Spain"),
            "European Space Agency (ESA)",
        )
        self.assertEqual(
            self.standardized("ESAC, CSIC, Ctr Astrobiol, INTA, Madrid, Spain"),
            "European Space Agency (ESA)",
        )
        self.assertEqual(
            self.raw("HUN-REN-ELTE Exoplanet Research Group, Szombathely, Hungary"),
            "HUN-REN-ELTE Exoplanet Research Group",
        )

    def test_standalone_inta_does_not_roll_up_to_csic(self):
        inta = "National Institute for Aerospace Technology (INTA)"
        for name in (
            "INTA", inta, "National Institute of Aerospace Technology (INTA)",
            "Instituto De Tecnica Aeroespacial",
            "Instituto Nacional de Técnica Aeroespacial «Esteban Terradas» (INTA)",
        ):
            with self.subTest(name=name):
                self.assertEqual(self.standardized(f"{name}, Torrejon de Ardoz, Spain"), inta)
        self.assertEqual(self.standardized("CSIC, Madrid, Spain"), "CSIC")
        # Hold whole CAB and Calar Alto spans at their existing labels pending review.
        self.assertEqual(self.standardized("CSIC-INTA - Centro de Astrobiologia (CAB), Madrid, Spain"), "CSIC")
        self.assertEqual(self.standardized("Observatorio Calar Alto, Gergal 04550, Almeria, Spain"),
                         "Observatorio Calar ALTO")

    def test_job_title_does_not_supply_institution_or_country(self):
        bureau = "Southwest Regional Air Traffic Management Bureau"
        role = "Caac Senior Engineer of Aviation Meteorology"
        result = resolve_entities(pd.DataFrame({"Affiliations": [f"{role}, {bureau}", role]}))
        affiliations = result["affiliations"]
        self.assertEqual(affiliations["Institution_Raw"].tolist(), [bureau])
        self.assertEqual(affiliations["Institution_Extracted"].tolist(), [bureau])
        self.assertTrue(affiliations["Country_Standardized"].isna().all())
        self.assertEqual(result["article_summary"]["Countries_Extracted"].tolist(), [[], []])
        self.assertEqual(result["article_summary"]["Institutions_Extracted"].tolist(), [[bureau], []])

    def test_villa_39_punctuation_variants_share_one_label(self):
        result = resolve_entities(pd.DataFrame({
            "Affiliations": [
                "Villa 39 Observ, Landers, CA 92285 USA",
                "Villa’39 Observatory, Landers, CA, United States",
                "Villa'39 Observatory, Landers, CA, United States",
            ],
        }))
        self.assertEqual(result["affiliations"]["Institution_Extracted"].tolist(), ["Villa 39 Observatory"] * 3)
        self.assertEqual(result["affiliations"]["Country_Standardized"].tolist(), ["United States"] * 3)

    def test_known_names_can_recover_fused_acronyms_and_legal_suffixes(self):
        self.assertEqual(
            self.standardized("KULeuven, Inst Sterrenkunde, Celestijnenlaan 200D, B-3001 Leuven, Belgium"),
            "KU Leuven",
        )
        self.assertEqual(
            self.standardized("Light Bridges, S.L., Las Palmas de Gran Canaria, Spain"),
            "Light Bridges S.L.",
        )

    def test_named_labs_and_explicit_parent_university_take_precedence(self):
        self.assertEqual(
            self.raw("Lab Nacl Astrofis, Rua Estados Unidos 154, BR-37504364 Itajub, MG, Brazil"),
            "Lab Nacl Astrofis",
        )
        self.assertEqual(
            self.raw("Laboratoire D'Astrophysique de L'EPFL, Observatoire, Switzerland"),
            "Laboratoire D'Astrophysique de L'EPFL",
        )
        self.assertEqual(
            self.standardized(
                "Ludwig Maximilians Univ Munchen, Univ Observ Munich, Scheinerstr 1, D-81679 Munich, Germany"
            ),
            "Ludwig Maximilian University of Munich (LMU)",
        )
        self.assertEqual(
            self.standardized("Univ Observ Munich, Scheinerstr 1, Munich, Germany"),
            "University Observatory Munich",
        )

    def test_fellowship_status_is_not_an_institution(self):
        self.assertIsNone(self.raw("LSST-DA Catalyst Fellow"))
        self.assertIsNone(self.raw("Lsstc Dsfp Fellow, France"))
        self.assertIsNone(self.raw("Observatoire, Switzerland"))

    def test_legacy_mitaka_alias_is_address_evidence_not_an_institution(self):
        abc = "National Institutes of Natural Sciences - AstroBiology Center"
        observatory = "National Institutes of Natural Sciences - National Astronomical Observatory of Japan"
        self.assertEqual(self.raw(f"{abc}, Mitaka, Tokyo, Japan"), abc)
        self.assertEqual(
            self.raw(f"Okayama Astrophysical Observatory, {observatory}, Mitaka, Tokyo, Japan"),
            observatory,
        )
        self.assertEqual(
            self.raw("Astrobiol Ctr, 2-21-1 Osawa, Mitaka, Tokyo 1818588, Japan"),
            "Astrobiol Ctr",
        )
        self.assertEqual(
            self.standardized("Natl Astron Observ Japan, 2-21-1 Osawa, Mitaka, Japan"),
            "National Astronomical Observatory of Japan (NAOJ)",
        )
        result = resolve_entities(pd.DataFrame({
            "Affiliations": [
                "Mitaka, Tokyo, Japan",
                "Osawa 2-21-1 Mitaka, Japan",
                "PRESTO, JST, 2-21-1 Osawa, Mitaka, Tokyo 1818588, Japan",
            ],
        }))
        self.assertEqual(result["article_summary"]["Institutions_Extracted"].tolist(), [[], [], []])
        self.assertEqual(result["article_summary"]["Countries_Extracted"].tolist(), [["Japan"]] * 3)
        self.assertEqual(result["audit"]["unresolved_institutions"]["Occurrences"].sum(), 3)
        # Parsing address evidence doesn't remove an entry from the legacy dictionary.
        self.assertIn("mitaka", self.lookup)

    def test_standalone_marie_curie_funding_is_not_an_institution(self):
        result = resolve_entities(pd.DataFrame({
            "Affiliations": [
                "Marie Sklodowska Curie Act, Paris, France",
                "Marie Skłodowska-Curie Actions (MSCA), Brussels, Belgium",
                "Marie Skłodowska-Curie Actions (MSCA), Royal Observatory of Belgium, Brussels, Belgium",
            ],
        }))
        summary = result["article_summary"]
        self.assertEqual(summary["Institutions_Extracted"].tolist()[:2], [[], []])
        self.assertEqual(summary["Countries_Extracted"].tolist(), [["France"], ["Belgium"], ["Belgium"]])
        self.assertEqual(summary["Institutions_Extracted"].iloc[2], ["Royal Observatory of Belgium"])

    def test_standalone_address_and_program_fragments_do_not_count_as_institutions(self):
        result = resolve_entities(pd.DataFrame({
            "Affiliations": [
                "Place Eugene Bataillon, Montpellier, France",
                "Oxford, Didcot, United Kingdom",
                "Technology, Gilbert, AZ, United States",
                "PRESTO, JST, Meguro Ku, 3-8-1 Komaba, Tokyo 1538902, Japan",
                "School of Engineering and Applied Science, Princeton, NJ, United States",
            ],
        }))
        summary = result["article_summary"]
        self.assertEqual(summary["Institutions_Extracted"].tolist(), [[], [], [], [], []])
        self.assertEqual(summary["Countries_Extracted"].tolist(), [
            ["France"], ["United Kingdom"], ["United States"], ["Japan"], ["United States"],
        ])
        self.assertEqual(result["audit"]["unresolved_institutions"]["Occurrences"].sum(), 5)

    def test_explicit_institution_is_preserved_alongside_location_or_program(self):
        self.assertEqual(self.raw("Oxford, University of Oxford, United Kingdom"), "University of Oxford")
        self.assertEqual(
            self.raw("PRESTO, Japan Sci & Technol Agcy, Meguro Ku, 3-8-1 Komaba, Tokyo 1538902, Japan"),
            "Japan Sci & Technol Agcy",
        )

    def test_joint_audit_lists_distinct_whole_matches_without_reassigning(self):
        joint = "CALTECH, NASA, Jet Prop Lab, Pasadena, CA USA"
        maryland = "Department of Physics, University of Maryland, College Park, MD, USA"
        result = resolve_entities(pd.DataFrame({
            "Affiliations": [joint, joint, maryland, "NASA, NASA Jet Propulsion Laboratory, USA"],
        }))
        audit = result["audit"]["multiple_named_institutions"]
        self.assertEqual(len(audit), 1)
        self.assertEqual(audit.iloc[0].to_dict(), {
            "Affiliations_Cleaned": joint,
            "Known canonical candidates": "California Institute of Technology; National Aeronautics and Space Administration (NASA)",
            "Selected institution": "California Institute of Technology",
            "Occurrences": 2,
            "Additional institutions eligible for review": ["National Aeronautics and Space Administration (NASA)"],
            "Additional institutions credited": [],
        })
        self.assertEqual(result["article_summary"]["Institutions_Extracted"].iloc[0],
                         ["California Institute of Technology"])
        self.assertEqual(result["article_summary"]["Institutions_Network_Eligible"].iloc[0],
                         ["California Institute of Technology"])

    def test_joint_review_adds_publication_credit_without_inventing_network_evidence(self):
        joint = "CALTECH, NASA, Jet Prop Lab, Pasadena, CA USA"
        caltech = "California Institute of Technology"
        nasa = "National Aeronautics and Space Administration (NASA)"
        cornell = "Cornell University"
        data = pd.DataFrame({
            "Affiliations": [joint, f"{joint}; {joint}; Cornell University, USA", f"{joint}; NASA, USA"],
        })
        result = resolve_entities(data, joint_affiliation_credits={joint: [nasa, nasa]})
        articles = result["article_summary"]
        self.assertEqual(result["joint_affiliation_credits"], {joint: [nasa]})
        self.assertEqual(articles["Institutions_Extracted"].tolist(), [
            [caltech, nasa], [caltech, cornell, nasa], [caltech, nasa],
        ])
        self.assertEqual(articles["Institutions_Network_Eligible"].tolist(), [
            [caltech], [caltech, cornell], [caltech, nasa],
        ])
        self.assertEqual(articles["Countries_Extracted"].tolist(), [["United States"]] * 3)
        first = result["affiliations"].iloc[0]
        self.assertEqual(first["Institution_Extracted"], caltech)
        self.assertEqual(first["Institutions_Credited"], [caltech, nasa])
        audit = result["audit"]["multiple_named_institutions"].iloc[0]
        self.assertEqual(audit["Additional institutions credited"], [nasa])
        self.assertEqual(audit["Occurrences"], 4)
        stats = result["audit"]["summary"].set_index("Entity-resolution measure")["Value"]
        self.assertEqual(stats["Affiliations with additional reviewed credit"], 4)
        self.assertEqual(stats["Unique standardized institutions"], 3)

    def test_joint_review_rejects_missing_addresses_and_unsupported_institutions(self):
        joint = "CALTECH, NASA, Jet Prop Lab, Pasadena, CA USA"
        data = pd.DataFrame({"Affiliations": [joint, "Cornell University, USA"]})
        nasa = "National Aeronautics and Space Administration (NASA)"
        for approvals, message in [
            ({joint: ["Cornell University"]}, "Cannot give additional credit"),
            ({joint: ["California Institute of Technology"]}, "Cannot give additional credit"),
            ({"CALTECH, NASA, unknown address, USA": [nasa]}, "No joint affiliation review candidates"),
            ({"Cornell University, USA": [nasa]}, "No joint affiliation review candidates"),
            ({joint: nasa}, "must be a list of institution names"),
        ]:
            with self.subTest(approvals=approvals):
                with self.assertRaisesRegex(ValueError, message):
                    resolve_entities(data, joint_affiliation_credits=approvals)

    def test_review_and_primary_match_use_same_canonical_override_policy(self):
        joint = "CALTECH, DLR, Pasadena, CA USA"
        data = pd.DataFrame({"Affiliations": [joint]})
        dictionary = io.BytesIO(json.dumps({
            "California Institute of Technology": ["CALTECH"],
            "Helmholtz Association": ["DLR"],
        }).encode())
        result = resolve_entities(data, alias_json_file=dictionary, joint_affiliation_credits={joint: ["DLR"]})
        audit = result["audit"]["multiple_named_institutions"].iloc[0]
        self.assertEqual(audit["Additional institutions eligible for review"], ["DLR"])
        self.assertEqual(result["article_summary"]["Institutions_Extracted"].iloc[0],
                         ["California Institute of Technology", "DLR"])

    def test_lesia_full_name_wins_when_joint_observatory_names_are_known(self):
        lab = "Laboratoire d’Etudes Spatiales et d’Instrumentation en Astrophysique"
        office = "L'Observatoire de Paris"
        lookup = validate_institution_alias_json(io.BytesIO(json.dumps({
            "LESIA": [lab],
            "Paris Observatory": [office],
        }).encode()))["lookup"]
        names = set()
        raw = extract_institution_custom(f"{lab}, {office}, Paris, France", lookup, known_candidates=names)
        self.assertEqual(raw, lab)
        self.assertEqual(standardize_institution_name(raw, lookup, ResolutionStats()), "LESIA")
        self.assertEqual(names, {"LESIA", "Paris Observatory"})

    def test_unresolved_institutions_do_not_remove_country_evidence(self):
        rows = [
            "Independent Researcher, Toronto, Canada",
            "College of Computer, Mathematical, & Natural Sciences, College Park, MD, United States",
            "Based on Observations Obtained at the Canada-France-Hawaii Telescope (CFHT), "
            "Telescope Canada-France-Hawaii, Kamuela, HI, United States",
        ]
        result = resolve_entities(pd.DataFrame({"Title": ["A", "B", "C"], "Affiliations": rows}))
        summary = result["article_summary"]
        self.assertEqual(summary["Institutions_Extracted"].tolist(), [[], [], []])
        self.assertEqual(summary["Countries_Extracted"].tolist(), [["Canada"], ["United States"], ["United States"]])
        self.assertEqual(result["audit"]["unresolved_institutions"]["Occurrences"].sum(), 3)
        self.assertIn("Some affiliations did not identify an institution.", result["warnings"])


if __name__ == "__main__":
    unittest.main()
