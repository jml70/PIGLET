function L = vec2chol(h, N)
    % L = vec2chol(h, N)
    % encode upper triangular N x N complex matrix h 
    arguments
        h       (:,1) double    {mustBeReal}
        N       (1,1) double    {mustBePositive,mustBeInteger}
    end
    assert(length(h) == N^2, 'h must be N^2 x 1 vector');

    H = reshape(h, [N N]);
    L = triu(H) - 1i*tril(H,-1)';
end