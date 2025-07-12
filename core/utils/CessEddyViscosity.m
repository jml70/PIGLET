function nuT = CessEddyViscosity(z, h, Re_tau, A, kappa)
    % nuT = CessEddyViscosity(z, Re_tau, A, kappa)
    % 
    % evaluates the Cess (1958) Eddy Viscosity model 
    % following (2.1) in Madhusudanan (2019)
    arguments
        z       (:,:)           % wall normal position
        h       (1,1) = 1       % channel height
        Re_tau  (1,1) = 180     % skin friction Reynolds number
        A       (1,1) = 25.4    % amplitude parameter in van Driest's wall law
        kappa   (1,1) = 0.426   % von Karman constant
    end
    z   = z/h;% normalise coordinate
    %nuT = 1/2 + 1/2 * sqrt(1 + kappa^2*Re_tau^2/9 * (2*z-z.^2).^2 .* (3-4*z+z.^2).^2 .* (1 - exp(-Re_tau*z/A)).^2 );
    %nuT = 1/2 + 1/2*sqrt(1 + 1*( (1/3)*kappa*Re_tau*(1 - z.^2).*(1 + 2*z.^2).*(1 - exp(-(1 - abs(z))*Re_tau/A)) ).^2 );

    % Reynolds-Tiederman eddy viscosity 
    nuT = 0.5*( (1 + 1*( (1/3)*kappa*Re_tau*(1 - z.^2).*(1 + 2*z.^2).*(1 - exp(-(1 - abs(z))*Re_tau/A)) ).^2 ).^(1/2))+0.5;
end