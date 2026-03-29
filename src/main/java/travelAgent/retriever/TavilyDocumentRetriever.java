package travelAgent.retriever;

import lombok.extern.slf4j.Slf4j;
import org.springframework.ai.document.Document;
import org.springframework.ai.rag.Query;
import org.springframework.ai.rag.retrieval.search.DocumentRetriever;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Component;
import org.springframework.web.client.RestTemplate;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

@Slf4j
@Component
public class TavilyDocumentRetriever implements DocumentRetriever {

    private static final String TAVILY_API_URL = "https://api.tavily.com/search";

    private final RestTemplate restTemplate = new RestTemplate();

    @Value("${tavily.api-key}")
    private String apiKey;

    @Override
    public List<Document> retrieve(Query query) {
        try {
            Map<String, Object> request = new HashMap<>();
            request.put("api_key", apiKey);
            request.put("query", query.text());
            request.put("search_depth", "basic");
            request.put("max_results", 5);
            request.put("include_answer", false);

            Map<String, Object> response = restTemplate.postForObject(
                    TAVILY_API_URL, request, Map.class);

            if (response == null || !response.containsKey("results")) {
                return List.of();
            }

            List<Map<String, Object>> results =
                    (List<Map<String, Object>>) response.get("results");

            List<Document> documents = new ArrayList<>();
            for (int i = 0; i < results.size(); i++) {
                Map<String, Object> r = results.get(i);
                String content = (String) r.getOrDefault("content", "");
                if (content.isBlank()) continue;

                Document doc = new Document(content);
                doc.getMetadata().put("source_type", "tavily");
                doc.getMetadata().put("url",   r.getOrDefault("url",   ""));
                doc.getMetadata().put("title", r.getOrDefault("title", ""));
                doc.getMetadata().put("rank",  i);
                documents.add(doc);
            }
            return documents;

        } catch (Exception e) {
            log.warn("Tavily search failed: {}", e.getMessage());
            return List.of();
        }
    }
}