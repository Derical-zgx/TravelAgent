package travelAgent.service;

import reactor.core.publisher.Flux;

public interface ChatService {

    public Flux<String> chat(String input);
}
