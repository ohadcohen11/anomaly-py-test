"""
Configuration File
Contains all vertical configurations and settings
"""

VERTICALS = {
    "DATING": {
        "name": "Dating",
        "advertiser_ids": [76, 82, 100048, 100329, 100521, 100500],  # All dating markets
        "advertiser_details": {
            76: "top5-datingsites.com (US)",
            82: "top5-datingsites.co.uk (UK)",
            100048: "top5-datingsites.FR (France)",
            100329: "top5-datingsites.AUS (Australia)",
            100521: "top5-datingsites.com-Canada (Canada)",
            100500: "top5-datingsites.com-leadgen (Leadgen)"
        },
        "primary_cpa_metric": "COTAL",  # CPA = Cost Per Acquisition = COTAL for Dating
        "brands": [
            "Match.com (USA)", "Date My Age", "Ourtime (USA)",
            "eHarmony.com (USA)", "Date.com", "BeNaughty (USA)",
            "Stir", "SilverSingles (USA)", "GaysTryst (USA)",
            "Elite Singles (USA)", "Flirt (USA)", "OurLove"
        ]
    },
    "VOIP": {
        "name": "VOIP Services",
        "advertiser_ids": [133, 174, 172, 100141, 100458],
        "primary_cpa_metric": "CPAL",
        "brands": []
    },
    "POS": {
        "name": "POS Providers", 
        "advertiser_ids": [100051, 100281, 100341, 100452, 100135, 100431, 100338, 100530],
        "primary_cpa_metric": "CPAL",
        "brands": []
    },
    "MS": {
        "name": "Merchant Services",
        "advertiser_ids": [100159, 100278, 100587, 100183, 100425, 100494, 100581, 100548],
        "primary_cpa_metric": "CPAL",
        "brands": []
    },
    "CRM": {
        "name": "CRM Software",
        "advertiser_ids": [146, 100132, 100545, 100473],
        "primary_cpa_metric": "CPAL",
        "brands": []
    },
    "WEBSITE_BUILDERS": {
        "name": "Website Builders",
        "advertiser_ids": [113, 100398, 100554, 100557, 134, 100123, 100536],
        "primary_cpa_metric": "CPAL",
        "brands": []
    },
    "MATTRESSES": {
        "name": "Mattresses",
        "advertiser_ids": [168, 100054, 100147, 100099],
        "primary_cpa_metric": "CPAS",  # Cost per approved sale for e-commerce
        "brands": []
    },
    "PAYROLL": {
        "name": "Payroll Services",
        "advertiser_ids": [100153, 100186, 100428, 100497],
        "primary_cpa_metric": "CPAL",
        "brands": []
    }
}
