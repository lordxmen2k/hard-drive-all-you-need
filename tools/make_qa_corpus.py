import re, json
CAP=set("paris rome tokyo beijing london berlin madrid lisbon moscow cairo nairobi ottawa canberra brasilia buenos mexico delhi kabul algiers bogota caracas havana copenhagen tallinn accra athens budapest tehran kingston vilnius valletta lusaka harare dodoma kampala kigali bamako niamey dakar abuja luanda maputo windhoek gaborone maseru mbabane kathmandu thimphu dhaka colombo male islamabad riyadh doha kuwait manama muscat sanaa amman beirut damascus baghdad ankara tirana skopje podgorica sarajevo zagreb ljubljana bratislava warsaw prague vienna bern brussels amsterdam luxembourg dublin reykjavik oslo stockholm helsinki".split())
COU=set("afghanistan algeria argentina australia austria bahrain bangladesh belgium bosnia botswana brazil bulgaria cambodia cameroon canada chad chile china colombia croatia cuba cyprus denmark ecuador egypt estonia ethiopia fiji finland france georgia germany ghana greece hungary iceland india indonesia iran iraq ireland israel italy jamaica japan jordan kazakhstan kenya kuwait laos latvia lebanon lithuania luxembourg madagascar malawi malaysia mali malta mexico moldova mongolia morocco mozambique myanmar namibia nepal netherlands nigeria norway oman pakistan panama paraguay peru philippines poland portugal qatar romania russia rwanda senegal serbia singapore slovakia slovenia somalia spain sudan sweden switzerland syria taiwan tajikistan tanzania thailand togo tunisia turkey uganda ukraine uruguay uzbekistan vanuatu venezuela vietnam yemen zambia zimbabwe".split())
lines=open("data/simplewiki_lead.txt").read().split("\n")
out=[]; qa=[]
for ln in lines:
    out.append(ln)
    low=ln.lower()
    found=set()
    for m in re.finditer(r"(?:^|\.\s|\s)the capital (?:city )?of ([a-z]+) is ([a-z]+)", low):
        if m.group(1) in COU and m.group(2) in CAP: found.add((m.group(1),m.group(2)))
    for m in re.finditer(r"([a-z]+) is the capital (?:city |and largest city |and most populous city |and biggest city )?of ([a-z]+)", low):
        if m.group(2) in COU and m.group(1) in CAP: found.add((m.group(2),m.group(1)))
    for e,a in found:
        out.append("what is the capital of %s ? %s ."%(e,a))
        out.append("what is %s 's capital ? %s ."%(e,a))
        out.append("the capital of %s is %s ."%(e,a))
        qa.append((e,a))
print("qa facts", len(set(qa)), "lines", len(out))
open("data/simplewiki_qa.txt","w").write("\n".join(out))
json.dump(sorted(set(qa)), open("eval/qa_capital.json","w"))
