import pandas as pd
import numpy as np
import random
from typing import List, Tuple
import re

class SyntheticDataGenerator:
    def __init__(self, random_seed=42):
        np.random.seed(random_seed)
        random.seed(random_seed)
        
        # Enhanced real news templates (more diverse and realistic)
        self.real_templates = [
            "According to official reports from {source}, {event} occurred in {location} on {date}. The incident involved {details} and authorities have confirmed {confirmation}. The investigation is ongoing and updates will be provided as they become available.",
            "Recent studies published in {journal} show that {research_finding} has significant implications for {field}. The research team led by {researcher} analyzed data from {sample_size} participants over {duration} of study.",
            "Government officials announced today that {policy_change} will take effect starting {date}. The new regulations aim to {purpose} and are expected to impact {affected_group} across the region.",
            "Economic indicators released by {institution} reveal that {economic_metric} has {trend} by {percentage}% compared to last quarter. Analysts suggest this reflects {explanation} and could lead to {outcome}.",
            "The {organization} has issued a statement regarding {issue}, confirming that {confirmation}. This development follows {background} and is expected to {outcome} in the coming months.",
            "Scientific research conducted at {university} has discovered that {discovery} could potentially {benefit}. The findings were published in {journal} after {duration} of study involving {participants}.",
            "International cooperation between {country1} and {country2} has resulted in {achievement}. The partnership, established in {year}, focuses on {focus_area} and has already shown {results}.",
            "Healthcare professionals have reported that {medical_development} shows promising results in treating {condition}. Clinical trials involving {participants} patients demonstrated {outcome} with minimal side effects.",
            "Environmental data collected over {timeframe} indicates that {environmental_metric} has {trend}. This information was gathered using {methodology} and analyzed by {expert} from multiple institutions.",
            "Educational institutions have implemented {educational_change} to improve {outcome}. The program, funded by {funding_source}, has already shown {results} in pilot studies across {sample_size} schools.",
            "Breaking news: {event} has been reported in {location}. Emergency services are responding to the situation and have advised residents to {advice}. More information will be released as the situation develops.",
            "A new report from {institution} reveals that {finding} could have significant implications for {field}. The study, which involved {participants}, found that {result} when compared to previous research.",
            "Officials from {organization} have announced that {announcement}. The decision comes after {reasoning} and will affect approximately {affected_number} people in the region."
        ]
        
        # Enhanced fake news templates (more subtle and realistic)
        self.fake_templates = [
            # Subtle misinformation
            "Sources close to {authority} have revealed that {allegation}. While officials have not confirmed these reports, {implication} according to {unverified_source}.",
            "A leaked document suggests that {conspiracy} may be true. The document, which has not been independently verified, claims that {allegation} and {implication}.",
            "According to {unverified_source}, {claim} has been happening for {timeframe}. The report, which cannot be confirmed through official channels, suggests that {implication}.",
            "An anonymous insider has claimed that {authority} is hiding {secret}. The source, who spoke on condition of anonymity, stated that {allegation} and {implication}.",
            "Recent reports indicate that {claim} might be more widespread than previously thought. While official data is limited, {unverified_source} suggests that {implication}.",
            
            # Manipulated statistics
            "Statistics show that {false_statistic} has increased dramatically. According to {biased_source}, this represents a {exaggeration}% increase over previous estimates.",
            "Data analysis reveals that {misleading_claim} is affecting {exaggerated_number} people. The figures, compiled from {unreliable_source}, indicate that {implication}.",
            "A study by {questionable_organization} found that {false_finding}. The research, which has not been peer-reviewed, suggests that {allegation}.",
            
            # Emotional manipulation
            "You won't believe what {celebrity} just revealed about {topic}. The shocking truth about {secret} will change everything you know about {subject}.",
            "This {sensational_claim} is being kept secret by {authority}. The truth about {conspiracy} has finally been exposed by {whistleblower}.",
            "Breaking: {authority_figure} admits the truth about {secret}. The revelation about {conspiracy} will shock the world and {implication}.",
            
            # False urgency
            "URGENT: {authority} has just announced {false_claim}. This developing story about {conspiracy} could affect millions of people worldwide.",
            "EXCLUSIVE: Sources reveal that {allegation} is happening right now. The situation regarding {conspiracy} is escalating and {implication}.",
            "JUST IN: {unverified_source} has uncovered evidence that {claim}. This revelation about {secret} could change everything we know about {topic}.",
            
            # Cherry-picked information
            "While most media ignores this story, {biased_source} has been reporting that {claim}. The evidence suggests that {allegation} and {implication}.",
            "Unlike mainstream media, {alternative_source} has been covering the real story about {conspiracy}. Their investigation reveals that {allegation}.",
            "While official sources deny it, {unreliable_source} has documented evidence that {claim}. The truth about {secret} is finally coming to light.",
            
            # Outdated information presented as current
            "Recent developments have confirmed that {old_news} is still relevant today. The ongoing situation regarding {topic} shows that {misleading_claim}.",
            "Updated reports indicate that {outdated_info} continues to be a major issue. The current data about {topic} reveals that {false_implication}.",
            
            # False correlations
            "Research shows a correlation between {unrelated_topic1} and {unrelated_topic2}. While correlation doesn't equal causation, {biased_interpretation}.",
            "Data indicates that {false_correlation} may be connected. The relationship between {topic1} and {topic2} suggests that {misleading_conclusion}.",
            
            # Appeal to authority (false)
            "Leading experts in {field} have warned that {false_claim}. The consensus among {fake_experts} is that {allegation} and {implication}.",
            "According to {fake_expert}, {false_finding} represents a major breakthrough. The implications of this discovery about {topic} are {exaggeration}.",
            
            # False context
            "In a related story, {unrelated_event} may be connected to {false_connection}. The timing of these events suggests that {misleading_implication}.",
            "While seemingly unrelated, {event1} and {event2} may be part of a larger pattern. The evidence indicates that {false_theory}.",
            
            # Manufactured controversy
            "Controversy has erupted over {manufactured_issue}. Critics argue that {false_claim} while supporters maintain that {counter_claim}.",
            "The debate over {fake_controversy} has intensified after {false_event}. Proponents of {false_theory} claim that {allegation}.",
            
            # False eyewitness accounts
            "An eyewitness who was present at {fake_event} described seeing {false_observation}. The witness, who spoke on condition of anonymity, stated that {allegation}.",
            "Multiple sources who were at the scene of {false_event} reported that {false_description}. These accounts, which cannot be independently verified, suggest {implication}."
        ]
        
        # Enhanced real news components
        self.real_components = {
            'source': ['Reuters', 'Associated Press', 'BBC News', 'The New York Times', 'The Guardian', 'NPR', 'PBS', 'CBS News', 'ABC News', 'NBC News', 'CNN', 'Fox News', 'Wall Street Journal', 'Washington Post', 'USA Today'],
            'event': ['a major policy announcement', 'significant economic growth', 'a breakthrough in medical research', 'a successful space mission', 'a diplomatic agreement', 'a climate change initiative', 'a technological advancement', 'a social reform program', 'a scientific discovery', 'an environmental development'],
            'location': ['Washington D.C.', 'New York', 'London', 'Geneva', 'Tokyo', 'Berlin', 'Paris', 'Toronto', 'Sydney', 'Singapore', 'Brussels', 'Rome', 'Madrid', 'Amsterdam', 'Vienna'],
            'date': ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'this week', 'yesterday', 'today', 'last week', 'recently', 'earlier this month'],
            'details': ['comprehensive analysis', 'extensive research', 'thorough investigation', 'detailed examination', 'careful study', 'in-depth review', 'systematic evaluation'],
            'confirmation': ['the accuracy of the information', 'the validity of the claims', 'the reliability of the data', 'the authenticity of the reports', 'the findings are consistent', 'the results are significant'],
            'journal': ['Nature', 'Science', 'The Lancet', 'JAMA', 'NEJM', 'Cell', 'PNAS', 'PLOS ONE', 'Scientific Reports', 'Nature Medicine'],
            'research_finding': ['a new treatment method', 'an innovative approach', 'a breakthrough discovery', 'a significant advancement', 'a novel solution', 'an effective intervention', 'a promising development'],
            'field': ['medicine', 'technology', 'environmental science', 'economics', 'social policy', 'education', 'public health', 'artificial intelligence', 'climate science', 'renewable energy'],
            'researcher': ['Dr. Smith', 'Professor Johnson', 'Dr. Williams', 'Professor Brown', 'Dr. Davis', 'Professor Wilson', 'Dr. Miller', 'Professor Garcia', 'Dr. Martinez', 'Professor Anderson'],
            'sample_size': ['1,000', '2,500', '5,000', '10,000', '15,000', '20,000', '3,500', '7,500', '12,000', '25,000'],
            'policy_change': ['new healthcare regulations', 'updated tax policies', 'revised education standards', 'enhanced security measures', 'environmental protection laws', 'consumer protection rules'],
            'purpose': ['improve public welfare', 'enhance economic stability', 'promote social equity', 'ensure public safety', 'protect the environment', 'strengthen national security'],
            'affected_group': ['working families', 'small businesses', 'students', 'senior citizens', 'healthcare workers', 'teachers', 'farmers', 'manufacturers'],
            'institution': ['Federal Reserve', 'World Bank', 'IMF', 'OECD', 'UN', 'WHO', 'CDC', 'EPA', 'FDA', 'NASA', 'NIH'],
            'economic_metric': ['unemployment rate', 'inflation rate', 'GDP growth', 'consumer confidence', 'housing prices', 'stock market index', 'trade deficit'],
            'trend': ['increased', 'decreased', 'remained stable', 'improved', 'declined', 'fluctuated', 'recovered', 'stabilized'],
            'percentage': ['2.5', '3.2', '1.8', '4.1', '2.9', '3.7', '1.5', '2.1', '3.8', '1.9'],
            'explanation': ['strong consumer demand', 'effective government policies', 'robust market conditions', 'successful economic reforms', 'technological innovation', 'increased productivity'],
            'organization': ['United Nations', 'World Health Organization', 'Centers for Disease Control', 'Federal Bureau of Investigation', 'Environmental Protection Agency', 'Food and Drug Administration', 'National Institutes of Health'],
            'issue': ['climate change', 'public health', 'international security', 'economic development', 'social justice', 'education reform', 'technological advancement'],
            'background': ['months of planning', 'extensive consultation', 'thorough analysis', 'careful consideration', 'detailed research', 'comprehensive review'],
            'outcome': ['benefit millions of people', 'improve quality of life', 'enhance public safety', 'promote economic growth', 'protect the environment', 'strengthen communities'],
            'university': ['Harvard University', 'MIT', 'Stanford University', 'Oxford University', 'Cambridge University', 'Yale University', 'Princeton University', 'Columbia University'],
            'discovery': ['a new protein', 'a novel compound', 'an innovative technique', 'a breakthrough method', 'an effective treatment', 'a revolutionary approach'],
            'benefit': ['treat cancer', 'reduce pollution', 'improve efficiency', 'enhance performance', 'prevent disease', 'save energy'],
            'duration': ['three years', 'five years', 'two years', 'four years', 'six months', 'eighteen months', 'three months'],
            'country1': ['United States', 'United Kingdom', 'Germany', 'France', 'Japan', 'Canada', 'Australia', 'Italy', 'Spain', 'Netherlands'],
            'country2': ['China', 'India', 'Brazil', 'South Korea', 'Mexico', 'South Africa', 'Nigeria', 'Indonesia', 'Thailand', 'Vietnam'],
            'achievement': ['a trade agreement', 'a research partnership', 'a cultural exchange program', 'a security cooperation', 'an environmental initiative', 'a technological collaboration'],
            'year': ['2020', '2021', '2022', '2023', '2019', '2024'],
            'focus_area': ['technology', 'healthcare', 'education', 'environment', 'security', 'trade', 'culture', 'science'],
            'medical_development': ['a new drug', 'an innovative therapy', 'a breakthrough treatment', 'a novel procedure', 'an advanced diagnostic tool', 'a revolutionary surgery'],
            'condition': ['diabetes', 'cancer', 'heart disease', 'Alzheimer\'s', 'depression', 'arthritis', 'asthma', 'hypertension'],
            'participants': ['500', '1,000', '2,000', '3,000', '5,000', '750', '1,500', '4,000'],
            'advice': ['stay indoors', 'avoid the area', 'follow official updates', 'remain calm', 'contact emergency services', 'monitor local news'],
            'finding': ['a significant correlation', 'an important pattern', 'a notable trend', 'a key insight', 'a crucial discovery', 'a vital connection'],
            'result': ['improved outcomes', 'better results', 'enhanced effectiveness', 'increased success rates', 'reduced complications', 'faster recovery times'],
            'announcement': ['new funding for research', 'updated safety protocols', 'expanded services', 'improved regulations', 'enhanced support programs'],
            'reasoning': ['extensive public consultation', 'careful analysis of data', 'review of best practices', 'consideration of stakeholder feedback'],
            'affected_number': ['50,000', '100,000', '250,000', '500,000', '1 million', '2 million', '75,000', '150,000']
        }
        
        # Enhanced fake news components (more realistic and subtle)
        self.fake_components = {
            # Subtle misinformation elements
            'authority': ['the Pentagon', 'the CIA', 'the FDA', 'the CDC', 'the WHO', 'NASA', 'the FBI', 'the NSA', 'the Department of Justice', 'the Treasury Department'],
            'allegation': ['they knew all along', 'it\'s all a cover-up', 'the truth is being suppressed', 'they don\'t want you to know', 'evidence has been hidden', 'officials are lying', 'the real story is different'],
            'implication': ['everything will change', 'the world will be different', 'society will collapse', 'the truth will be revealed', 'people will be shocked', 'the system will fail'],
            'unverified_source': ['an insider', 'a whistleblower', 'a confidential source', 'someone with knowledge', 'a reliable informant', 'a trusted contact'],
            'claim': ['something suspicious is happening', 'officials are hiding information', 'the media isn\'t reporting the truth', 'there\'s more to this story', 'evidence is being destroyed'],
            'secret': ['the real truth', 'what really happened', 'the hidden agenda', 'the secret plan', 'the actual evidence', 'the suppressed data'],
            'conspiracy': ['the government is hiding aliens', 'vaccines cause autism', '5G towers spread COVID', 'the moon landing was faked', 'chemtrails control the weather', 'big pharma suppresses cures', 'the election was rigged', 'climate change is a hoax'],
            'timeframe': ['decades', 'years', 'months', 'centuries', 'generations', 'since the beginning', 'all along'],
            
            # False statistics and data
            'false_statistic': ['crime rates', 'unemployment numbers', 'inflation data', 'economic growth', 'health statistics', 'environmental metrics'],
            'exaggeration': ['300', '500', '1000', '2000', '5000', '10000'],
            'exaggerated_number': ['millions', 'tens of millions', 'hundreds of millions', 'billions', 'trillions'],
            'biased_source': ['our investigation', 'reliable sources', 'insider reports', 'confidential data', 'leaked information'],
            'unreliable_source': ['anonymous sources', 'unverified reports', 'leaked documents', 'confidential files', 'secret recordings'],
            'misleading_claim': ['something is wrong', 'officials are lying', 'the truth is hidden', 'evidence is suppressed', 'the real story is different'],
            'false_finding': ['a major discovery', 'shocking revelations', 'hidden evidence', 'suppressed data', 'secret information'],
            'questionable_organization': ['independent researchers', 'alternative media', 'citizen journalists', 'concerned scientists', 'truth seekers'],
            
            # Emotional manipulation
            'celebrity': ['Tom Hanks', 'Oprah Winfrey', 'Elon Musk', 'Bill Gates', 'Taylor Swift', 'LeBron James', 'Robert De Niro', 'Meryl Streep'],
            'topic': ['the real truth', 'what really happened', 'the hidden agenda', 'the secret plan', 'the actual story'],
            'sensational_claim': ['amazing discovery', 'incredible breakthrough', 'shocking revelation', 'mind-blowing truth', 'unbelievable findings'],
            'whistleblower': ['a former employee', 'an insider', 'a concerned citizen', 'a government worker', 'a corporate executive'],
            'authority_figure': ['a former president', 'a retired general', 'a whistleblower', 'an insider', 'a government official', 'a corporate executive'],
            
            # False urgency
            'false_claim': ['something major is happening', 'officials are panicking', 'the truth is coming out', 'evidence is being destroyed'],
            'false_event': ['a secret meeting', 'a hidden operation', 'a cover-up attempt', 'a suppressed report', 'a destroyed evidence'],
            
            # Biased sources
            'biased_source': ['alternative media', 'independent journalists', 'citizen reporters', 'truth organizations', 'freedom fighters'],
            'alternative_source': ['independent media', 'citizen journalists', 'truth seekers', 'freedom fighters', 'alternative news'],
            'unreliable_source': ['anonymous sources', 'confidential informants', 'leaked documents', 'secret recordings', 'insider reports'],
            
            # Outdated information
            'old_news': ['previous scandals', 'past controversies', 'historical events', 'earlier incidents', 'former policies'],
            'outdated_info': ['old statistics', 'previous data', 'historical records', 'past reports', 'former studies'],
            'misleading_implication': ['something is connected', 'there\'s a pattern', 'officials are hiding something', 'the truth is suppressed'],
            
            # False correlations
            'unrelated_topic1': ['social media usage', 'vaccination rates', 'economic policies', 'environmental regulations', 'education standards'],
            'unrelated_topic2': ['crime rates', 'health outcomes', 'social unrest', 'climate change', 'technological advancement'],
            'biased_interpretation': ['this suggests a connection', 'the data indicates a link', 'there\'s clearly a relationship', 'this proves causation'],
            'topic1': ['one phenomenon', 'a specific trend', 'certain data', 'particular statistics'],
            'topic2': ['another event', 'different outcomes', 'other results', 'alternative findings'],
            'misleading_conclusion': ['they are connected', 'one causes the other', 'there\'s a hidden link', 'officials are hiding the truth'],
            
            # False experts
            'field': ['medicine', 'science', 'economics', 'politics', 'technology', 'environment'],
            'false_experts': ['leading researchers', 'prominent scientists', 'distinguished professors', 'renowned experts'],
            'fake_expert': ['Dr. Johnson', 'Professor Smith', 'Dr. Williams', 'Professor Brown', 'Dr. Davis'],
            'exaggeration': ['revolutionary', 'groundbreaking', 'unprecedented', 'extraordinary', 'incredible'],
            
            # False context
            'unrelated_event': ['recent developments', 'current events', 'ongoing situations', 'emerging trends'],
            'false_connection': ['a larger conspiracy', 'a hidden agenda', 'a secret plan', 'a coordinated effort'],
            'event1': ['one incident', 'a specific occurrence', 'certain events', 'particular situations'],
            'event2': ['another situation', 'different circumstances', 'other incidents', 'alternative events'],
            'false_theory': ['they are connected', 'there\'s a pattern', 'officials are coordinating', 'it\'s all planned'],
            
            # Manufactured controversy
            'manufactured_issue': ['a policy decision', 'a scientific finding', 'an economic report', 'a social trend'],
            'false_claim': ['something is wrong', 'officials are hiding truth', 'the data is manipulated', 'the story is false'],
            'counter_claim': ['everything is fine', 'officials are honest', 'the data is accurate', 'the story is true'],
            'fake_controversy': ['a controversial policy', 'a disputed finding', 'a debated report', 'a contested trend'],
            'false_event': ['a secret meeting', 'a hidden operation', 'a suppressed report', 'a destroyed evidence'],
            'false_theory': ['a conspiracy theory', 'a hidden agenda', 'a secret plan', 'a coordinated effort'],
            
            # False eyewitness accounts
            'fake_event': ['a secret meeting', 'a hidden operation', 'a suppressed incident', 'a covered-up event'],
            'false_observation': ['something suspicious', 'unusual activity', 'strange behavior', 'concerning actions'],
            'false_description': ['what they saw', 'the events that occurred', 'the activities they witnessed', 'the incidents they observed']
        }
    
    def generate_real_news(self, num_samples: int) -> List[str]:
        """Generate synthetic real news articles with enhanced diversity"""
        articles = []
        for _ in range(num_samples):
            template = random.choice(self.real_templates)
            article = template
            
            # Replace placeholders with real components
            for key, values in self.real_components.items():
                placeholder = f"{{{key}}}"
                if placeholder in article:
                    article = article.replace(placeholder, random.choice(values))
            
            articles.append(article)
        return articles
    
    def generate_fake_news(self, num_samples: int) -> List[str]:
        """Generate synthetic fake news articles with enhanced realism"""
        articles = []
        for _ in range(num_samples):
            template = random.choice(self.fake_templates)
            article = template
            
            # Replace placeholders with fake components
            for key, values in self.fake_components.items():
                placeholder = f"{{{key}}}"
                if placeholder in article:
                    article = article.replace(placeholder, random.choice(values))
            
            articles.append(article)
        return articles
    
    def generate_enhanced_dataset(self, num_real: int = 2000, num_fake: int = 2000) -> pd.DataFrame:
        """Generate an enhanced, more realistic synthetic dataset"""
        print(f"Generating {num_real} real news samples...")
        real_articles = self.generate_real_news(num_real)
        
        print(f"Generating {num_fake} fake news samples...")
        fake_articles = self.generate_fake_news(num_fake)
        
        # Create DataFrame
        data = []
        for text in real_articles:
            data.append({'content': text, 'label': 'real', 'title': ''})
        for text in fake_articles:
            data.append({'content': text, 'label': 'fake', 'title': ''})
        
        df = pd.DataFrame(data)
        return df.sample(frac=1.0, random_state=42).reset_index(drop=True)

def create_enhanced_dataset():
    """Create an enhanced dataset with more realistic synthetic data"""
    generator = SyntheticDataGenerator(random_seed=42)
    
    # Generate more samples for better training
    synthetic_df = generator.generate_enhanced_dataset(num_real=3000, num_fake=3000)
    
    print(f"Generated {len(synthetic_df)} synthetic samples")
    print(f"Real: {len(synthetic_df[synthetic_df['label'] == 'real'])}")
    print(f"Fake: {len(synthetic_df[synthetic_df['label'] == 'fake'])}")
    
    # Load original data if available
    from data_loading import load_liar_split
    try:
        original_df = load_liar_split('train')
        print(f"Loaded {len(original_df)} original samples")
        # Combine datasets
        combined_df = pd.concat([original_df, synthetic_df], ignore_index=True)
        return combined_df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    except:
        return synthetic_df

if __name__ == "__main__":
    # Test the enhanced generator
    generator = SyntheticDataGenerator()
    df = generator.generate_enhanced_dataset(num_real=100, num_fake=100)
    print(f"Generated enhanced dataset with {len(df)} samples")
    print(f"Real news: {sum(df['label'] == 'real')} samples")
    print(f"Fake news: {sum(df['label'] == 'fake')} samples")
    print("\nSample real news:")
    print(df[df['label'] == 'real']['content'].iloc[0])
    print("\nSample fake news:")
    print(df[df['label'] == 'fake']['content'].iloc[0])
