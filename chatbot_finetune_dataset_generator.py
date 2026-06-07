import requests
import json
import time
from collections import defaultdict

BASE = "https://api.jolpi.ca/ergast/f1"

def fetch_json(url, retries=5, delay=1.0):
    print(f"Fetching: {url}")
    for _ in range(retries):
        try:
            response = requests.get(url)
            if response.status_code == 429:
                time.sleep(10)
                continue
            response.raise_for_status()
            return response.json()
        except:
            time.sleep(delay)
    return None

def get_total_rounds(year):
    url = f"{BASE}/{year}.json"
    data = fetch_json(url)
    return len(data['MRData']['RaceTable']['Races'])

def compile_f1_data(start=1950, end=2024):
    all_data = []
    driver_stats = defaultdict(lambda: {"wins": 0, "podiums": 0, "championships": 0, "yearly": defaultdict(lambda: {"wins": 0, "podiums": 0})})
    constructor_stats = defaultdict(lambda: {"wins": 0, "podiums": 0, "championships": 0, "yearly": defaultdict(lambda: {"wins": 0, "podiums": 0})})

    for year in range(start, end + 1):
        try:
            total_rounds = get_total_rounds(year)
        except:
            continue

        for rnd in range(1, total_rounds + 1):
            url = f"{BASE}/{year}/{rnd}/results.json"
            data = fetch_json(url)
            if not data: continue
            races = data['MRData']['RaceTable']['Races']
            if not races: continue
            race = races[0]
            race_name = race['raceName']
            results = race['Results']

            for i, r in enumerate(results):
                pos = int(r.get("position", 1000))
                driver = r['Driver']
                constructor = r['Constructor']
                d_name = f"{driver['givenName']} {driver['familyName']}"
                c_name = constructor['name']

                all_data.append({
                    "instruction": f"What was the finishing position of {d_name} in the {year} {race_name}?",
                    "input": "",
                    "output": f"{d_name} finished in position {pos} in the {year} {race_name}."
                })

                if pos == 1:
                    driver_stats[d_name]['wins'] += 1
                    driver_stats[d_name]['yearly'][year]['wins'] += 1
                    constructor_stats[c_name]['wins'] += 1
                    constructor_stats[c_name]['yearly'][year]['wins'] += 1

                    all_data.append({
                        "instruction": f"Who won the {year} {race_name}?",
                        "input": "",
                        "output": f"{d_name} driving for {c_name} won the {year} {race_name}."
                    })

                if pos <= 3:
                    driver_stats[d_name]['podiums'] += 1
                    driver_stats[d_name]['yearly'][year]['podiums'] += 1
                    constructor_stats[c_name]['podiums'] += 1
                    constructor_stats[c_name]['yearly'][year]['podiums'] += 1

                if 'FastestLap' in r and r['FastestLap'].get('rank') == '1':
                    time_str = r['FastestLap']['Time']['time']
                    all_data.append({
                        "instruction": f"What was the fastest lap in the {year} {race_name}?",
                        "input": "",
                        "output": f"{d_name} set the fastest lap in the {year} {race_name} with a time of {time_str}."
                    })

        for rnd in range(1, total_rounds + 1):
            url = f"{BASE}/{year}/{rnd}/qualifying.json"
            data = fetch_json(url)
            if not data: continue
            races = data['MRData']['RaceTable']['Races']
            if not races: continue
            race = races[0]
            race_name = race['raceName']
            results = race['QualifyingResults']
            for idx, r in enumerate(results, start=1):
                driver = r['Driver']
                d_name = f"{driver['givenName']} {driver['familyName']}"
                q1 = r.get('Q1', 'N/A')
                q2 = r.get('Q2', 'N/A')
                q3 = r.get('Q3', 'N/A')

                all_data.append({
                    "instruction": f"What were the qualifying times for {d_name} at the {year} {race_name}?",
                    "input": "",
                    "output": f"{d_name} qualified with times: Q1 = {q1}, Q2 = {q2}, Q3 = {q3}."
                })

                all_data.append({
                    "instruction": f"What was the qualifying position of {d_name} at the {year} {race_name}?",
                    "input": "",
                    "output": f"{d_name} qualified in position {idx} at the {year} {race_name}."
                })

        url = f"{BASE}/{year}/driverStandings.json"
        data = fetch_json(url)
        if data:
            standings = data['MRData']['StandingsTable']['StandingsLists']
            if standings:
                top_driver = standings[0]['DriverStandings'][0]['Driver']
                d_name = f"{top_driver['givenName']} {top_driver['familyName']}"
                all_data.append({
                    "instruction": f"Who won the Formula 1 World Championship in {year}?",
                    "input": "",
                    "output": f"{d_name} won the Formula 1 Drivers' Championship in {year}."
                })
                driver_stats[d_name]['championships'] += 1

        url = f"{BASE}/{year}/constructorStandings.json"
        data = fetch_json(url)
        if data:
            standings = data['MRData']['StandingsTable']['StandingsLists']
            if standings:
                top_constructor = standings[0]['ConstructorStandings'][0]['Constructor']
                c_name = top_constructor['name']
                all_data.append({
                    "instruction": f"Who won the Constructors' Championship in {year}?",
                    "input": "",
                    "output": f"{c_name} won the Constructors' Championship in {year}."
                })
                constructor_stats[c_name]['championships'] += 1

    for name, stats in driver_stats.items():
        all_data.append({
            "instruction": f"How many wins does {name} have in Formula 1?",
            "input": "",
            "output": f"{name} has {stats['wins']} career wins in Formula 1."
        })
        all_data.append({
            "instruction": f"How many podiums does {name} have in Formula 1?",
            "input": "",
            "output": f"{name} has {stats['podiums']} career podiums in Formula 1."
        })
        all_data.append({
            "instruction": f"How many championships has {name} won?",
            "input": "",
            "output": f"{name} has won {stats['championships']} Formula 1 Drivers' Championships."
        })
        for year, ystats in stats["yearly"].items():
            all_data.append({
                "instruction": f"How many wins did {name} have in {year}?",
                "input": "",
                "output": f"{name} won {ystats['wins']} races in the {year} Formula 1 season."
            })
            all_data.append({
                "instruction": f"How many podiums did {name} have in {year}?",
                "input": "",
                "output": f"{name} had {ystats['podiums']} podiums in the {year} Formula 1 season."
            })

    for name, stats in constructor_stats.items():
        all_data.append({
            "instruction": f"How many wins does {name} have in Formula 1?",
            "input": "",
            "output": f"{name} has {stats['wins']} career wins in Formula 1."
        })
        all_data.append({
            "instruction": f"How many podiums does {name} have in Formula 1?",
            "input": "",
            "output": f"{name} has {stats['podiums']} career podiums in Formula 1."
        })
        all_data.append({
            "instruction": f"How many Constructors' Championships has {name} won?",
            "input": "",
            "output": f"{name} has won {stats['championships']} Constructors' Championships."
        })
        for year, ystats in stats["yearly"].items():
            all_data.append({
                "instruction": f"How many wins did {name} have in {year}?",
                "input": "",
                "output": f"{name} won {ystats['wins']} races in the {year} Formula 1 season."
            })
            all_data.append({
                "instruction": f"How many podiums did {name} have in {year}?",
                "input": "",
                "output": f"{name} had {ystats['podiums']} podiums in the {year} Formula 1 season."
            })

    return all_data

if __name__ == "__main__":
    dataset = compile_f1_data(1950, 2024)
    with open("f1_llama_dataset_all_data.json", "w") as f:
        json.dump(dataset, f, indent=2)
    print("✅ Saved: f1_llama_dataset_all_data.json")
