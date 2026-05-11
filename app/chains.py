from dotenv import load_dotenv
import os
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.exceptions import OutputParserException
from langchain_groq import ChatGroq

load_dotenv()
os.getenv("GROQ_API_KEY")

class Chain:
        def __init__(self):
            self.llm= ChatGroq(
                model="llama-3.3-70b-versatile",
                temperature=0,
                groq_api_key=os.getenv('GROQ_API_KEY')
            )
        def extract_jobs(self, cleaned_text):
            prompt_extract = PromptTemplate.from_template(
                """
                    ### SCRAPED TEXT DROM WEBSITE:
                    {page_data}
                    ### INSTRUCTION:
                    The acraped text is from the career's page of a website.
                    Your job is to extract the job psotings and return them in JSON fromat containing the following fields:
                    following fileds: 'role','expericence','skills' and 'description'.
                    Only return the valid JSON.
                    ### VALID JSON(NO PREAMBLE):
                """
                )
            chain_extract= prompt_extract | self.llm
            res = chain_extract.invoke(input={"page_data": cleaned_text})
            try:
                json_parser = JsonOutputParser()
                res = json_parser.parse(res.content)
            except OutputParserException:
                raise OutputParserException("Context too big. Unable to parse jobs")
            return res if isinstance(res, list) else [res]
        
        def write_mail(self, job, links):
            prompt_email = PromptTemplate.from_template(
                """
                    ### JOB DESCRIPTION:
                        {job_description}

                        ### INSTRUCTION:
                        You are Mohan, a business development executive at Atilq. Atliq ia an AI and Software Consulting company with the seamless integration of business
                        throught automated tools. Over our exceprince, we have empowered numberous enterprises with tailored solutions, process oprtimization,
                        cost reduction, and heightend overall efficiency.
                        Your job is to write a cold email to the client regarding the job mentioined above descibring the capabilities of Atilq in ful fulling needs
                        also add the most relevant ones from the following links to show case Atliq's portfolio {links}
                        Remeber you are Mohan, BDE at Atliq.
                        Do not provide a premable.
                        ### EMAIL (NO PREAMBLE):
                    #  """
            )
            chain_email = prompt_email | self.llm
            res = chain_email.invoke(input={"job_description": str(job), "links": links})
            return res.content
    #     self.llm = ChatGroq(
    # model="llama-3.3-70b-versatile",
    # temperature=0,
    # groq_api_key=os.getenv('GROQ_API_KEY')
    # )
        
    
    # other params...)

if __name__ == "__main__":
    print(os.getenv("GROQ_API_KEY"))