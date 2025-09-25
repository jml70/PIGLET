function Ubar = meanFlow(obj, pos)
    % meanFlow
    % 
    % evaluate the mean velocity at the specified positions
    %
    % Input:
    %   pos     (3,n_pos) spatial coordinates at which to evaluate mean flow
    %
    % Output:
    %   Ubar    (3,n_pos) mean velocity at specified positions
    arguments
        obj     (1,1)   IncompressibleGP
        pos     (:,:)   double
    end

    %% find mean velocity U(x) from weights
    Ubar         = obj.evaluateWeightsAt(obj.meanWeight, pos);
end