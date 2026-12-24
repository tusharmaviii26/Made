import json,re,time
from decimal import Decimal
from llama_cpp import Llama
from audit import TOPICS,AVOID
from data_build import ROOT
def enum(x):return {'type':'string','enum':list(x)}
def amount(text):
    m=re.search(r'(\d[\d,]*(?:\.\d+)?)\s*(lakh|lac|crore|k)?\b',text,re.I)
    if not m:return None
    v=Decimal(m[1].replace(',',''))*{'lakh':100000,'lac':100000,'crore':10000000,'k':1000,'':1}[(m[2] or '').lower()]
    return int(v) if v==int(v) else None
class Language:
    def __init__(self):
        self.m=Llama(model_path=str(ROOT/'models/qwen.gguf'),n_ctx=3072,n_threads=3,seed=27017,verbose=False)
        self.tokens=0;self.calls=0
    def fields(self,system,question,schema):
        r=self.m.create_chat_completion(messages=[{'role':'system','content':system},{'role':'user','content':question}],response_format={'type':'json_object','schema':{'type':'object','properties':schema,'required':list(schema),'additionalProperties':False}},temperature=0,max_tokens=180)
        self.tokens+=r['usage']['total_tokens'];self.calls+=1
        return json.loads(r['choices'][0]['message']['content'])
    def brief(self,text):
        d=self.fields('Extract the primary topic, goal, audience as written and primary exclusion. If no exclusion is mentioned choose none.',text,{'topic':enum(TOPICS),'goal':enum(['awareness','first purchase','repeat purchase']),'avoid':enum(['none',*AVOID]),'audience':{'type':'string'}})
        a={d['avoid']}-{'none'}
        for key,pat in {'adult':r'\badult\b','violence':r'\bviolen(?:t|ce)\b','medical claims':r'medical claims?','extreme dieting':'extreme diet'}.items():
            if re.search(pat,text,re.I):a.add(key)
        d['avoid']=sorted(a);return d
    def conflict(self,e):
        return self.fields('Decide how to treat a creator when a rising topic or high model forecast conflicts with an audit flag. A penalty lowers their allocation priority; a hold removes them. Choose the most relevant evidence field.',json.dumps(e),{'decision':enum(['penalty','hold','retain']),'reason':enum(['unusual activity','uncertain prediction','topic momentum','historical performance'])})
