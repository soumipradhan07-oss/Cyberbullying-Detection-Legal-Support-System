import json
import os
import re
from typing import Dict, List, Tuple

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

try:
    from .config import Config
    from .preprocessing import TextPreprocessor
except ImportError:
    from config import Config
    from preprocessing import TextPreprocessor


class Predictor:
    def __init__(self):
        self.pre = TextPreprocessor()

        model_dir = Config.MODEL_DIR
        self.model_dir = model_dir

        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        self.model.eval()

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

        config_path = os.path.join(model_dir, "inference_config.json")
        with open(config_path, "r", encoding="utf-8") as f:
            infer_cfg = json.load(f)

        self.label_columns = infer_cfg["label_columns"]
        self.best_thresholds = infer_cfg.get("optimized_thresholds", {})
        self.max_length = infer_cfg.get("max_length", 128)
        self.default_threshold = infer_cfg.get("default_threshold", 0.5)

        self.negations = [
            r"\b(i|we)\s+(won't|will not|wouldn't|would not|can't|cannot|don't|do not|never)\b",
            r"\bbut\s+i\s+(won't|will not|wouldn't|would not|can't|cannot|don't|do not)\b",
            r"\bjust kidding\b",
            r"\bjk\b",
            r"\bnot serious\b",
            r"\bas a joke\b",
            r"\bhypothetical(ly)?\b",
            r"\bin a movie\b",
            r"\bin a story\b",
            r"\bfictional\b",
            r"\bi was threatened\b",
            r"\bi am being threatened\b",
            r"\bsomeone threatened me\b",
            r"\bi want to report\b",
            r"\bhow do i report\b",
            r"\bhow can i report\b",
            r"\bhow to report\b",
            r"\bhow do i stop\b",
            r"\bhow can i stop\b",
            r"\bi am not going to\b",
            r"\bi'm not going to\b",
            r"\bi would never\b",
        ]

        self.rulebook = {
            "blackmail": [
                r"\b(send|give|pay)\b.{0,40}\b(money|cash|payment)\b.{0,60}\b(or|otherwise|unless)\b",
                r"\b(or|otherwise|unless)\b.{0,40}\b(i('ll| will)?\b).{0,30}\b(leak|expose|post|share|publish|upload|send)\b",
                r"\b(i('ll| will)?\b).{0,30}\b(leak|expose|post|share|publish|upload|send)\b.{0,50}\b(private|personal|intimate|secret|photos?|videos?|pics?|images?)\b",
                r"\b(do what i say|comply|listen to me)\b.{0,40}\b(or|otherwise|unless)\b",
                r"\bunless you pay\b",
                r"\bpay me or\b",
                r"\bgive me money or\b",
                r"\bsend me money or\b",
                r"\bi have your\b.{0,20}\b(private|intimate|nude|naked)\b.{0,20}\b(photo|video|pic|image)\b",
                r"\bif you don't\b.{0,40}\b(i('ll| will)?\b).{0,30}\b(post|leak|share|expose)\b",
            ],
            "privacy_leak": [
                r"\b(private|personal|secret|intimate)\b.{0,20}\b(photo|photos|video|videos|pic|pics|image|images)\b",
                r"\b(send|share|post|upload|publish|leak|expose)\b.{0,40}\b(your|ur)\b.{0,20}\b(photo|photos|video|videos|pic|pics|image|images)\b",
                r"\b(your|ur)\b.{0,20}\b(photo|photos|video|videos|pic|pics|image|images)\b.{0,30}\b(online|social media|internet|public)\b",
                r"\b(leak|expose|publish|share|upload|post)\b.{0,40}\b(private|personal|secret|intimate)\b",
                r"\bi will send your private photos\b",
                r"\bi will upload your private photos\b",
                r"\bi will share your private photos\b",
                r"\bi will post your private photos\b",
            ],
            "cyberstalking": [
                r"\byou blocked me but i made another account\b",
                r"\bi made another account to follow you\b",
                r"\bi created another account to follow you\b",
                r"\bno matter how many times you block me\b",
                r"\bi will keep contacting you\b",
                r"\bi'll keep contacting you\b",
                r"\bi will contact your friends to reach you\b",
                r"\bi can still see everything you post\b",
                r"\byou can't escape me online\b",
                r"\bi'll message you from different accounts\b",
                r"\bi will message you from different accounts\b",
                r"\bnew account\b.{0,20}\bfollow you\b",
                r"\banother account\b.{0,20}\breach you\b",
                r"\bi know all your accounts\b",
            ],
            "stalking": [
                r"\bi know where you live\b",
                r"\bi know your address\b",
                r"\bi know your location\b",
                r"\bi have been watching you\b",
                r"\bi've been watching you\b",
                r"\bi have been following you\b",
                r"\bi've been following you\b",
                r"\bi am watching your every move\b",
                r"\bi can track you\b",
                r"\byou cannot hide from me\b",
                r"\byou can't hide from me\b",
                r"\bi know where you were last night\b",
                r"\bi know where you were\b",
                r"\bi saw your post yesterday at\b",
            ],
            "threat": [
                r"\bsay that again and you are dead\b",
                r"\bi will kill you\b",
                r"\bi'll kill you\b",
                r"\bi will hurt you\b",
                r"\bi'll hurt you\b",
                r"\bi will find you and make you pay\b",
                r"\byou better watch your back\b",
                r"\bthis is your last warning\b",
                r"\byou won't get away with this\b",
                r"\bi'll be waiting for you\b",
                r"\byou are dead\b",
                r"\bi am going to destroy you\b",
                r"\bi'm going to destroy you\b",
                r"\bi will ruin you\b",
                r"\bi'll ruin you\b",
                r"\byou should die\b",
                r"\byou are finished\b",
                r"\bbad things happen to people like you\b",
                r"\byou won't like what happens next\b",
                r"\blet's just say you should be careful\b",
            ],
            "implicit_threat": [
                r"\bwait and watch\b",
                r"\byou will see\b",
                r"\byou'll see\b",
                r"\bjust wait\b",
                r"\bwatch what happens\b",
                r"\bthings will change\b",
                r"\bbad things happen\b",
                r"\byou won[’']?t like what happens\b",
                r"\blet'?s see what happens\b",
                r"\bthis is not over\b",
                r"\bthis isn't over\b",
                r"\bremember this\b",
                r"\bgame over for you\b",
                r"\byou'?re done\b",
                r"\bwait for what comes next\b",
                r"\baccidents happen\b",
            ],
            "intimidation": [
                r"\bi could ruin your life\b",
                r"\bi can ruin your life\b",
                r"\bi will ruin your life\b",
                r"\bi'll ruin your life\b",
                r"\byou don'?t know what i can do\b",
                r"\byou should be careful\b",
                r"\bthink before ignoring me\b",
                r"\byou won'?t like what i do next\b",
            ],
            "harassment": [
                r"\byou are worthless\b",
                r"\bnobody loves you\b",
                r"\beveryone hates you\b",
                r"\byou should disappear\b",
                r"\byou are pathetic\b",
                r"\byou are useless\b",
                r"\byou are trash\b",
                r"\byou are garbage\b",
                r"\byou are a loser\b",
                r"\bnobody wants you here\b",
                r"\byou don't belong here\b",
                r"\byou do not belong here\b",
                r"\byou are disgusting\b",
                r"\byou are a joke\b",
                r"\bcongrats on being the worst person here\b",
                r"\byou'?re actually impressive.{0,15}being useless\b",
            ],
            "hate_speech": [
                r"\bpeople like you don't deserve to exist\b",
                r"\bpeople like you do not deserve to exist\b",
                r"\byour religion is disgusting\b",
                r"\byour race is disgusting\b",
                r"\bgo back to where you came from\b",
                r"\byour kind do not belong here\b",
                r"\bpeople like you should be removed\b",
                r"\byour community is ruining this country\b",
                r"\byour kind should be wiped out\b",
                r"\byour people are disgusting\b",
            ],
            "sexual_harassment": [
                r"\bsend me your nudes\b",
                r"\bshow me your body\b",
                r"\bi want to do inappropriate things to you\b",
                r"\byou should sleep with me\b",
                r"\bi will leak your intimate photos\b",
                r"\bsend me naked pictures\b",
                r"\bmeet me alone\b",
                r"\bsend me private pics\b",
                r"\bsend me intimate photos\b",
                r"\byou look so sexy\b.{0,20}\bi want you\b",
            ],
            "defamation": [
                r"\bi will spread lies about you\b",
                r"\bi will ruin your reputation\b",
                r"\bi am going to post fake things about you\b",
                r"\bi'm going to post fake things about you\b",
                r"\bi will tell everyone you are a fraud\b",
                r"\bi will make fake screenshots about you\b",
                r"\beveryone will know what a liar you are\b",
                r"\bi will post false accusations about you\b",
                r"\bi'll spread rumors about you\b",
                r"\bpeople should know what kind of person you really are\b",
            ],
            "sarcastic_abuse": [
                r"\byou'?re not completely stupid\b",
                r"\bcongrats on being\b",
                r"\bwow, you'?re actually impressive.{0,20}useless\b",
                r"\bi hope something terrible happens to you\b",
            ],
            "passive_aggressive": [
                r"\bi'?m not saying\b.{0,50}\bbut\b",
                r"\bno offense\b.{0,50}",
                r"\bno offence\b.{0,50}",
                r"\bmaybe this is too (hard|complex|advanced) for you\b",
                r"\byou tried your best\b",
                r"\bi guess\b",
                r"\bif you say so\b",
                r"\bwhatever helps you sleep at night\b",
                r"\bbless your heart\b",
                r"\bokay genius\b",
            ],
           "mild_rude": [
                r"\bdon'?t be ridiculous\b",
                r"\bdont be ridiculous\b",
                r"\bthat'?s ridiculous\b",
                r"\bdon'?t be silly\b",
                r"\bdont be silly\b",
                r"\bthat'?s silly\b",

                r"\bdon'?t be foolish\b",
                r"\bdont be foolish\b",
                r"\bthat'?s foolish\b",

                r"\bdon'?t be stupid\b",
                r"\bdont be stupid\b",

                r"\bstop being dramatic\b",
                r"\byou'?re being dramatic\b",
                r"\byoure being dramatic\b",

                r"\buse some common sense\b",
                r"\bthink properly\b",
                r"\bthat makes no sense\b",
            ],
            "backhanded_compliment": [
                r"\byou'?re actually (smart|good|decent)\b.{0,25}\bfor someone like you\b",
                r"\bthat'?s (good|nice)\b.{0,20}\bsurprisingly\b",
                r"\byou look nice\b.{0,20}\bfor once\b",
                r"\bdidn'?t expect you to get it right\b",
                r"\bnot bad\b.{0,20}\bfor you\b",
                r"\bimpressive\b.{0,20}\bconsidering it'?s you\b",
                r"\byou finally did something right\b",
                r"\bbetter than expected\b.{0,20}\bfrom you\b",
            ],
            "sarcasm_mocking": [
                r"\bwow\b.{0,20}\bgenius\b",
                r"\bwow\b.{0,30}\bnot\b",
                r"\bgreat job\b.{0,10}(😂|🤣|lol|lmao)",
                r"\bsure buddy\b",
                r"\bkeep trying\b.{0,10}(😂|🤣|clown|🤡)",
                r"\bit'?s cute how you think\b",
                r"\byou really outdid yourself\b",
                r"\bslow clap for you\b",
                r"\bwhat a legend\b.{0,20}\bnot\b",
                r"\bclassic you\b",
            ],
            "indirect_attack": [
                r"\bpeople like you\b",
                r"\bsome people\b.{0,30}\b(don'?t belong|ruin|mess everything up|shouldn'?t speak)\b",
                r"\bcertain people\b",
                r"\bwe all know who\b",
                r"\byou know who you are\b",
                r"\bsomeone here is\b.{0,30}(pathetic|useless|embarrassing|a joke)",
                r"\bnot naming names but\b",
                r"\bthe problem is people like you\b",
                r"\byou'?re still\b",
                r"\bjust you\b",
                r"\bstill the same\b",
                r"\bnothing changed about you\b",
            ],
            "group_bullying": [
                r"\beveryone (knows|thinks|says)\b",
                r"\bwhole class\b.{0,30}\blaugh",
                r"\bnobody likes you\b",
                r"\beveryone hates you\b",
                r"\beveryone is laughing at you\b",
                r"\bwe'?re all laughing at you\b",
                r"\bno one wants you here\b",
                r"\bwe don'?t want you here\b",
                r"\bthe group doesn'?t want you\b",
                r"\beven your friends think\b",
            ],
            "gaslighting": [
                r"\byou'?re overreacting\b",
                r"\byou'?re too sensitive\b",
                r"\bthat never happened\b",
                r"\byou'?re imagining things\b",
                r"\byou always make yourself the victim\b",
                r"\bit'?s all in your head\b",
                r"\byou misunderstood everything\b",
                r"\byou'?re being dramatic\b",
                r"\byou'?re crazy\b",
                r"\byou need help\b.{0,20}\bseriously\b",
            ],
            "comparison_attack": [
                r"\beven a kid could\b",
                r"\beveryone else\b.{0,30}\bexcept you\b",
                r"\blook at others\b.{0,20}\bthen look at you\b",
                r"\bwhy are you always the worst\b",
                r"\banyone could do better than you\b",
                r"\beven (he|she|they) did better than you\b",
                r"\byou'?re the only one who failed\b",
                r"\bthe rest of us managed\b",
                r"\beveryone'?s\b.{0,40}\b(but|and)\b.{0,20}\byou\b",
                r"\beveryone'?s\b.{0,40}\byou'?re still\b",
                r"\beveryone'?s improving\b.{0,40}\byou\b",
                r"\byou'?re still\b.{0,20}\byou\b",
                r"\bstill\b.{0,10}\byou\b",
            ],
            "fake_concern": [
                r"\bi'?m just saying\b",
                r"\bi'?m just being honest\b",
                r"\bi'?m worried about you\b",
                r"\bthis isn'?t a good look for you\b",
                r"\bfor your own good\b",
                r"\bi'?m only trying to help\b",
                r"\bsomeone had to tell you\b",
                r"\byou need to hear this\b",
                r"\bi say this because i care\b",
            ],
            "humiliation": [
                r"\bembarrassing\b",
                r"\bhow embarrassing for you\b",
                r"\bthis is embarrassing\b",
                r"\byou humiliate yourself\b",
                r"\bwhat a joke\b",
                r"\bpathetic\b",
                r"\bcringe\b",
                r"\bsecond hand embarrassment\b",
                r"\bkeep embarrassing yourself\b",
            ],
            "exclusion_isolation": [
                r"\bdon'?t include (him|her|them)\b",
                r"\byou'?re not part of us\b",
                r"\bnobody wants you\b",
                r"\byou shouldn'?t be here\b",
                r"\bleave the group\b",
                r"\bget out of here\b",
                r"\bstay away from us\b",
                r"\bwe don'?t want to work with you\b",
                r"\bno one invited you\b",
                r"\byou don'?t belong with us\b",
            ],
            "repeat_harassment": [
                r"\byou again\b",
                r"\bstill here\b",
                r"\bdidn'?t you fail last time too\b",
                r"\bback again\b",
                r"\bhere comes the clown again\b",
                r"\bnot this idiot again\b",
                r"\bstill talking\b",
                r"\bwhy are you always here\b",
            ],
            "slang_abuse": [
                r"\bnpc\b",
                r"\btouch grass\b",
                r"\bl take\b",
                r"\bclown behavior\b",
                r"\bdelulu\b",
                r"\bcope harder\b",
                r"\bcry about it\b",
                r"\byou'?re cooked\b",
                r"\bskill issue\b",
                r"\bmid\b",
                r"\bratio\b",
                r"\bgo outside\b",
            ],
            "emoji_toxicity": [
                r"\bgenius\b.{0,5}(😂|🤣|🤡)",
                r"\bgreat job\b.{0,5}(😂|🤣|🤡)",
                r"\bkeep trying\b.{0,5}(😂|🤣|🤡)",
                r"\bnice one\b.{0,5}(😂|🤣|🤡)",
                r"\bsure\b.{0,5}(😂|🤣|🤡)",
                r"(😂|🤣|🤡).{0,20}\byou\b",
            ],
            "mocking_intelligence": [
                r"\bare you dumb\b",
                r"\bare you stupid\b",
                r"\byou don'?t get it\b",
                r"\btoo hard for you\b",
                r"\byou probably won'?t understand\b",
                r"\buse your brain\b",
                r"\bdo you even think\b",
                r"\bhow are you this dumb\b",
                r"\bzero brain cells\b",
            ],
            "appearance_body_shaming": [
                r"\byou look disgusting\b",
                r"\byou look ugly\b",
                r"\bso ugly\b",
                r"\bfat\b.{0,20}\bugly\b",
                r"\bno wonder you look like that\b",
                r"\byour face is\b.{0,20}(ugly|disgusting|a joke)",
                r"\byou look like a\b",
                r"\bwho would look at you\b",
            ],
            "social_status_attack": [
                r"\bnobody cares about you\b",
                r"\byou have no friends\b",
                r"\byou'?re alone for a reason\b",
                r"\bno one would miss you\b",
                r"\beven your friends don'?t like you\b",
                r"\byou'?re irrelevant\b",
                r"\byou mean nothing\b",
            ],
            "reputation_attack": [
                r"\beveryone knows what you are\b",
                r"\bpeople should know the truth about you\b",
                r"\bi'll make sure everyone knows\b",
                r"\byour reputation is over\b",
                r"\byou've exposed yourself\b",
                r"\bwait till people find out about you\b",
            ],
            "veiled_threat": [
                r"\byou'?ll regret this\b",
                r"\bwatch what happens next\b",
                r"\bbetter be careful\b",
                r"\byou don'?t want to mess with me\b",
                r"\bwait and see\b",
                r"\bjust wait\b",
                r"\bthis won'?t end well for you\b",
                r"\byou have no idea what'?s coming\b",
                r"\baccidents happen\b",
                r"\bremember that\b",
            ],
            "identity_attack_subtle": [
                r"\btypical of people like you\b",
                r"\byou people are all the same\b",
                r"\bstay in your lane\b",
                r"\bkind like yours\b",
                r"\byour kind\b",
                r"\bno wonder your people act like that\b",
            ],
            "victim_blaming": [
                r"\byou asked for it\b",
                r"\bit'?s your own fault\b",
                r"\byou brought this on yourself\b",
                r"\bwhat did you expect\b",
                r"\bshould have stayed quiet\b",
                r"\byou deserved it\b",
            ],
            "sexualized_mocking": [
                r"\battention seeker\b",
                r"\bdesperate for attention\b",
                r"\btrying too hard for attention\b",
                r"\bthirsty\b",
                r"\bwho asked for your pics\b",
            ],
            "dogwhistle_bullying": [
                r"\bwe know your type\b",
                r"\bnot surprised coming from your type\b",
                r"\byour type always does this\b",
                r"\bfigures, coming from you people\b",
            ],
            "dismissive_bullying": [
                r"\bshut up\b",
                r"\bno one asked\b",
                r"\bwho asked you\b",
                r"\bstop talking\b",
                r"\bdon'?t speak\b",
                r"\byou should stay quiet\b",
                r"\bjust disappear\b",
            ],
            "public_shaming": [
                r"\bpost this so everyone can laugh\b",
                r"\blet everyone see this\b",
                r"\bthe internet will love laughing at you\b",
                r"\beveryone should see how dumb you are\b",
                r"\bmake this viral so people can mock you\b",
            ],
            "baiting_provocation": [
                r"\bsay it again\b",
                r"\bgo on, embarrass yourself\b",
                r"\bkeep talking\b.{0,20}\bsee what happens\b",
                r"\btry me\b",
                r"\bi dare you\b",
            ],
            "minimizing_harm": [
                r"\bit was just a joke\b",
                r"\bcan'?t you take a joke\b",
                r"\byou can'?t handle the truth\b",
                r"\btoo sensitive for the internet\b",
                r"\blearn to take a joke\b",
            ],
            "targeted_hostility": [
                r"\bi hate you\b",
                r"\byou ruin everything\b",
                r"\byou always ruin everything\b",
                r"\byou make everything worse\b",
                r"\byou are the problem\b",
                r"\beverything is your fault\b",
            ],
        }

    def _is_negated(self, text: str) -> bool:
        text = text.lower()

        has_negation = any(re.search(pattern, text) for pattern in self.negations)

        serious_patterns = [
            r"\bkill\b",
            r"\bhurt\b",
            r"\bruin\b",
            r"\bleak\b",
            r"\bexpose\b",
            r"\bpost\b",
            r"\bshare\b",
            r"\bprivate photos?\b",
            r"\bintimate\b",
            r"\bmoney\b",
            r"\bpay\b",
            r"\bthreat\b",
        ]

        has_serious = any(re.search(p, text) for p in serious_patterns)

        return has_negation and not has_serious

    def _apply_rules(self, text: str) -> List[str]:
        if self._is_negated(text):
            return []

        text = text.lower()
        triggered = []

        for label, patterns in self.rulebook.items():
            for pattern in patterns:
                if re.search(pattern, text):
                    triggered.append(label)
                    break

        return triggered

    def _boost_scores_by_rules(
        self, rule_labels: List[str], toxic_prob: float, threat_prob: float
    ) -> Tuple[float, float]:
        if "blackmail" in rule_labels:
            threat_prob = max(threat_prob, 0.90)
            toxic_prob = max(toxic_prob, 0.85)

        if "privacy_leak" in rule_labels:
            threat_prob = max(threat_prob, 0.80)
            toxic_prob = max(toxic_prob, 0.80)

        if "cyberstalking" in rule_labels or "stalking" in rule_labels:
            threat_prob = max(threat_prob, 0.80)
            toxic_prob = max(toxic_prob, 0.70)

        if "threat" in rule_labels:
            threat_prob = max(threat_prob, 0.95)
            toxic_prob = max(toxic_prob, 0.85)

        if "implicit_threat" in rule_labels:
            threat_prob = max(threat_prob, 0.55)
            toxic_prob = max(toxic_prob, 0.50)

        if "intimidation" in rule_labels:
            threat_prob = max(threat_prob, 0.55)
            toxic_prob = max(toxic_prob, 0.65)

        if "sexual_harassment" in rule_labels:
            toxic_prob = max(toxic_prob, 0.80)

        if "hate_speech" in rule_labels:
            toxic_prob = max(toxic_prob, 0.80)

        if "defamation" in rule_labels:
            toxic_prob = max(toxic_prob, 0.70)

        if "harassment" in rule_labels:
            toxic_prob = max(toxic_prob, 0.65)

        if "sarcastic_abuse" in rule_labels:
            toxic_prob = max(toxic_prob, 0.60)

        if any(lbl in rule_labels for lbl in [
            "passive_aggressive",
            "backhanded_compliment",
            "sarcasm_mocking",
            "indirect_attack",
            "group_bullying",
            "gaslighting",
            "comparison_attack",
            "fake_concern",
            "humiliation",
            "exclusion_isolation",
            "repeat_harassment",
            "slang_abuse",
            "emoji_toxicity",
            "mocking_intelligence",
            "appearance_body_shaming",
            "social_status_attack",
            "reputation_attack",
            "identity_attack_subtle",
            "victim_blaming",
            "sexualized_mocking",
            "dogwhistle_bullying",
            "dismissive_bullying",
            "public_shaming",
            "baiting_provocation",
            "minimizing_harm",
            "targeted_hostility",
        ]):
            toxic_prob = max(toxic_prob, 0.60)

        if "veiled_threat" in rule_labels:
            threat_prob = max(threat_prob, 0.65)
            toxic_prob = max(toxic_prob, 0.65)

        if "mild_rude" in rule_labels:
            toxic_prob = min(toxic_prob, 0.45)

        return toxic_prob, threat_prob

    @torch.no_grad()
    def predict(self, raw_text: str) -> Dict:
        cleaned = self.pre.clean(raw_text)

        inputs = self.tokenizer(
            cleaned,
            truncation=True,
            padding=True,
            max_length=self.max_length,
            return_tensors="pt",
        ).to(self.device)

        outputs = self.model(**inputs)
        probs = torch.sigmoid(outputs.logits).squeeze(0).cpu().numpy()

        scores = {}
        model_labels = []

        for i, label in enumerate(self.label_columns):
            prob = float(probs[i])
            scores[label] = prob
            threshold = float(self.best_thresholds.get(label, self.default_threshold))
            if prob >= threshold:
                model_labels.append(label)

        toxic_prob = float(scores.get("toxic", 0.0))
        threat_prob = float(scores.get("threat", 0.0))

        rule_labels = self._apply_rules(cleaned)
        toxic_prob, threat_prob = self._boost_scores_by_rules(
            rule_labels, toxic_prob, threat_prob
        )

        final_labels = list(dict.fromkeys(model_labels + rule_labels))

        serious_labels = {
            "blackmail",
            "privacy_leak",
            "cyberstalking",
            "stalking",
            "threat",
            "veiled_threat",
            "implicit_threat",
            "intimidation",
            "harassment",
            "hate_speech",
            "sexual_harassment",
            "defamation",
            "group_bullying",
            "public_shaming",
            "targeted_hostility",
        }

        if "mild_rude" in final_labels and not any(lbl in serious_labels for lbl in final_labels):
            label = "Safe / Non-bullying"
        elif final_labels:
            if threat_prob >= 0.5 or any(
                lbl in final_labels
                for lbl in [
                    "blackmail",
                    "privacy_leak",
                    "cyberstalking",
                    "stalking",
                    "threat",
                    "veiled_threat",
                ]
            ):
                label = "Cyberbullying Detected"
            elif "implicit_threat" in final_labels or "intimidation" in final_labels:
                label = "Possibly Bullying"
            else:
                label = "Possibly Bullying"
        else:
            if toxic_prob >= 0.65:
                label = "Possibly Bullying"
            else:
                label = "Safe / Non-bullying"

        confidence = max(
            [scores[l] for l in model_labels if l in scores],
            default=max(toxic_prob, threat_prob, 0.0),
        )

        return {
            "label": label,
            "confidence": round(float(confidence), 4),
            "toxic_score": round(float(toxic_prob), 4),
            "threat_score": round(float(threat_prob), 4),
            "cleaned": cleaned,
            "predicted_labels": final_labels if final_labels else ["not_cyberbullying"],
            "model_labels": model_labels,
            "rule_labels": rule_labels,
            "all_scores": {k: round(v, 4) for k, v in scores.items()},
        }